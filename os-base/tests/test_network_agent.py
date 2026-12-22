# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Static IP configuration: validation, atomic write and rollback.

Runs the real ``NetworkAgent.set_ip_config`` against a temp networkd
directory, a fixed interface and recorded ``reload``/``reconfigure_link``
calls. No D-Bus, no networkd.
"""
import os
import threading
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from agent import network_agent as mod
from agent.network_agent import NetworkAgent

IFINDEX, IFACE = 2, "enP8p1s0"


class Networkd:
    """Records the reload/reconfigure sequence; either call can be scripted to fail."""

    def __init__(self):
        self.calls = []
        self.fail_reload = False
        self.fail_reconfigure = False

    def reload(self):
        self.calls.append("reload")
        if self.fail_reload:
            self.fail_reload = False  # fail once: the rollback's reload succeeds
            raise RuntimeError("networkd: Reload failed")

    def reconfigure_link(self, ifindex):
        self.calls.append(("reconfigure", ifindex))
        if self.fail_reconfigure:
            self.fail_reconfigure = False
            raise RuntimeError("networkd: ReconfigureLink failed")


@pytest.fixture
def rig(monkeypatch, tmp_path):
    monkeypatch.setattr(mod, "NETWORKD_DIR", str(tmp_path))
    monkeypatch.setattr(NetworkAgent, "_discover",
                        staticmethod(lambda: {"wired": (IFINDEX, IFACE)}))
    networkd = Networkd()
    monkeypatch.setattr(mod.networkd, "reload", networkd.reload)
    monkeypatch.setattr(mod.networkd, "reconfigure_link", networkd.reconfigure_link)
    path = tmp_path / f"10-conecsa-{IFACE}.network"
    return NetworkAgent(), networkd, path


def _static(agent, **overrides):
    kwargs = dict(interface="wired", method="static", address="192.168.10.20",
                  prefix=24, gateway="192.168.10.1", dns=["1.1.1.1", "8.8.8.8"])
    kwargs.update(overrides)
    return agent.set_ip_config(**kwargs)


class TestApply:
    def test_static_writes_the_managed_file_and_applies_it(self, rig):
        agent, networkd, path = rig
        result = _static(agent)
        assert result["success"] is True
        assert path.read_text() == (
            f"[Match]\nName={IFACE}\n\n[Network]\nDHCP=no\n"
            "Address=192.168.10.20/24\nGateway=192.168.10.1\n"
            "DNS=1.1.1.1\nDNS=8.8.8.8\n")
        assert oct(path.stat().st_mode & 0o777) == "0o644"
        assert networkd.calls == ["reload", ("reconfigure", IFINDEX)]
        assert [f for f in os.listdir(path.parent) if ".tmp-" in f] == []

    def test_auto_writes_a_dhcp_file(self, rig):
        agent, _, path = rig
        assert agent.set_ip_config("wired", "auto")["success"] is True
        assert "DHCP=yes" in path.read_text()

    def test_empty_dns_entries_are_skipped(self, rig):
        agent, _, path = rig
        assert _static(agent, dns=["", "9.9.9.9"])["success"] is True
        assert path.read_text().count("DNS=") == 1


class TestValidation:
    @pytest.mark.parametrize("field,value,fragment", [
        ("address", "192.168.10", "address"),
        ("address", "10.0.0.1\nDNS=6.6.6.6", "address"),
        ("address", "example.com", "address"),
        ("prefix", 0, "Address and prefix are required"),
        ("prefix", 33, "Prefix length"),
        ("prefix", "24\nGateway=6.6.6.6", "prefix"),
        ("gateway", "gw.local", "gateway"),
        ("gateway", "192.168.10.1\nDNS=6.6.6.6", "gateway"),
        ("dns", ["1.1.1.1", "not-an-ip"], "DNS"),
        ("dns", ["1.1.1.1\nAddress=6.6.6.6/8"], "DNS"),
    ])
    def test_bad_values_are_rejected_before_anything_is_written(
            self, rig, field, value, fragment):
        agent, networkd, path = rig
        result = _static(agent, **{field: value})
        assert result["success"] is False
        assert fragment.lower() in result["message"].lower()
        assert not path.exists()
        assert networkd.calls == []

    def test_unknown_method_is_rejected(self, rig):
        agent, networkd, path = rig
        assert agent.set_ip_config("wired", "manual")["success"] is False
        assert not path.exists()


class TestRollback:
    def test_a_failed_reload_restores_the_previous_file_and_reapplies_it(self, rig):
        agent, networkd, path = rig
        assert _static(agent)["success"] is True
        before = path.read_bytes()
        networkd.calls.clear()

        networkd.fail_reload = True
        result = _static(agent, address="192.168.10.99")
        assert result["success"] is False
        assert "restored" in result["message"]
        assert path.read_bytes() == before
        # Failed apply, then the rollback's own reload + reconfigure.
        assert networkd.calls == ["reload", "reload", ("reconfigure", IFINDEX)]

    def test_a_failed_reconfigure_restores_the_previous_file(self, rig):
        agent, networkd, path = rig
        assert agent.set_ip_config("wired", "auto")["success"] is True
        before = path.read_bytes()

        networkd.fail_reconfigure = True
        result = _static(agent)
        assert result["success"] is False
        assert path.read_bytes() == before
        assert networkd.calls[-2:] == ["reload", ("reconfigure", IFINDEX)]

    def test_a_failure_with_no_previous_file_removes_the_new_one(self, rig):
        agent, networkd, path = rig
        networkd.fail_reload = True
        assert _static(agent)["success"] is False
        assert not path.exists()
        assert [f for f in os.listdir(path.parent) if ".tmp-" in f] == []


class TestWhileTheAccessPointIsUp:
    """A Wi-Fi change is refused outright while the radio is an access point:
    the guard raises before any interface is discovered or any file written."""

    @pytest.fixture
    def guarded(self, rig, monkeypatch):
        agent, networkd, path = rig
        agent._ap = SimpleNamespace(active=True)
        monkeypatch.setattr(NetworkAgent, "_discover",
                            staticmethod(lambda: pytest.fail("discovery must not run")))
        return agent, networkd, path

    def test_a_wifi_ip_change_is_refused(self, guarded):
        agent, networkd, path = guarded
        with pytest.raises(mod.AccessPointActive, match="stop it before changing Wi-Fi"):
            _static(agent, interface="wifi")
        assert networkd.calls == [] and not path.exists()

    def test_connect_and_forget_are_refused(self, guarded):
        agent, *_ = guarded
        with pytest.raises(mod.AccessPointActive):
            agent.connect_wifi("site", "passphrase")
        with pytest.raises(mod.AccessPointActive):
            agent.forget_wifi("site")

    def test_a_wired_change_still_goes_through(self, rig):
        agent, networkd, path = rig
        agent._ap = SimpleNamespace(active=True)
        assert _static(agent)["success"]
        assert path.exists()

    def test_the_guard_is_idle_without_an_access_point(self, rig):
        agent, *_ = rig
        assert agent._ap is None
        agent._ap = SimpleNamespace(active=False)
        assert _static(agent)["success"]


class _WiredAp:
    """The access point agent's wired-network side, scripted."""

    wired = True
    active = True

    def __init__(self, outcome=(True, "")):
        self.radio = threading.RLock()
        self.outcome = outcome
        self.followed = []
        self.leases = []
        self.lease_reads = []
        self.applied: Callable[[], Any] = lambda: None

    def port_lines(self):
        return ["IPv4ProxyARP=yes", "IPForward=ipv4"]

    def wired_lease(self):
        self.lease_reads.append(self.applied())
        return 4_242

    def follow_wired(self, expected=None, lease_before=None):
        self.followed.append(expected)
        self.leases.append(lease_before)
        return self.outcome


class TestWithTheAccessPointOnTheWiredNetwork:
    """AP_WIRED: the port's file keeps the proxy-ARP and forwarding lines and
    a running access point follows the port, or the change is undone."""

    def test_a_static_change_keeps_the_forwarding_lines(self, rig):
        agent, _networkd, path = rig
        agent._ap = _WiredAp()
        assert _static(agent)["success"]
        assert path.read_text() == (
            f"[Match]\nName={IFACE}\n\n[Network]\nDHCP=no\n"
            "Address=192.168.10.20/24\nGateway=192.168.10.1\n"
            "DNS=1.1.1.1\nDNS=8.8.8.8\nIPv4ProxyARP=yes\nIPForward=ipv4\n")

    def test_reapplying_dhcp_keeps_the_forwarding_lines(self, rig):
        agent, _networkd, path = rig
        agent._ap = _WiredAp()
        assert agent.set_ip_config("wired", "auto")["success"]
        body = path.read_text().splitlines()
        assert body[-4:] == ["DHCP=yes", "LinkLocalAddressing=ipv4",
                             "IPv4ProxyARP=yes", "IPForward=ipv4"]

    def test_the_file_the_agent_wrote_is_one_prepare_port_leaves_alone(self, rig):
        from agent import wired_ap
        agent, networkd, path = rig
        agent._ap = _WiredAp()
        assert _static(agent)["success"]
        before = (path.read_bytes(), list(networkd.calls))
        wired_ap.prepare_port({"wired": (IFINDEX, IFACE)}, networkd_dir=str(path.parent),
                              flag_path=str(path.parent / "flag"), start_unit=lambda _u: None)
        assert (path.read_bytes(), networkd.calls) == before

    def test_the_access_point_is_told_the_address_to_wait_for(self, rig):
        agent, _networkd, _path = rig
        ap = agent._ap = _WiredAp((True, "The access point moved"))
        result = _static(agent, address="192.168.20.5", prefix=23)
        assert result["success"] and result["message"].endswith("The access point moved")
        assert ap.followed == ["192.168.20.5/23"]
        agent.set_ip_config("wired", "auto")
        assert ap.followed[-1] is None, "a DHCP address is not known in advance"

    def test_the_lease_is_read_before_the_port_is_reconfigured(self, rig):
        agent, networkd, _path = rig
        ap = agent._ap = _WiredAp()
        ap.applied = lambda: list(networkd.calls)
        networkd.calls.clear()
        assert agent.set_ip_config("wired", "auto")["success"]
        assert ap.lease_reads == [[]], "read once, before reload and reconfigure"
        assert ap.leases == [4_242]

    def test_the_change_is_undone_when_the_access_point_cannot_follow(self, rig):
        agent, networkd, path = rig
        agent._ap = _WiredAp()
        assert agent.set_ip_config("wired", "auto")["success"]
        before = path.read_bytes()
        networkd.calls.clear()
        agent._ap = _WiredAp((False, "The wired port did not get a DHCP lease on its network"))
        result = _static(agent)
        assert not result["success"]
        assert "DHCP lease" in result["message"] and "restored" in result["message"]
        assert path.read_bytes() == before
        assert networkd.calls == ["reload", ("reconfigure", IFINDEX)] * 2

    def test_the_radio_is_held_across_both_halves(self, rig, monkeypatch):
        agent, _networkd, _path = rig
        ap = agent._ap = _WiredAp()
        seen = []
        reload = mod.networkd.reload
        monkeypatch.setattr(mod.networkd, "reload",
                            lambda: (seen.append(_free_from_another_thread(ap.radio)), reload()))
        follow = ap.follow_wired
        ap.follow_wired = lambda expected=None, lease_before=None: (
            seen.append(_free_from_another_thread(ap.radio)), follow(expected, lease_before))[1]
        assert _static(agent)["success"]
        assert seen == [False, False]
        assert _free_from_another_thread(ap.radio)

    def test_a_wifi_change_does_not_gain_the_lines(self, rig, monkeypatch):
        agent, _networkd, path = rig
        ap = agent._ap = _WiredAp()
        ap.active = False
        monkeypatch.setattr(NetworkAgent, "_discover", staticmethod(lambda: {"wifi": (IFINDEX, IFACE)}))
        assert _static(agent, interface="wifi")["success"]
        assert "ProxyARP" not in path.read_text() and ap.followed == []


def _free_from_another_thread(lock) -> bool:
    """Whether *lock* can be taken by a thread that is not the caller."""
    got = []

    def probe():
        if lock.acquire(blocking=False):
            lock.release()
            got.append(True)
        else:
            got.append(False)

    worker = threading.Thread(target=probe)
    worker.start()
    worker.join(1.0)
    return got == [True]


class TestTheRadioDuringAWifiChange:
    """A Wi-Fi change holds the access point's radio lock from the check to
    the end of the change, so a start cannot slip in between the two."""

    def test_a_wifi_change_holds_the_radio_until_it_is_done(self, rig, monkeypatch):
        agent, networkd, path = rig
        ap = SimpleNamespace(active=False, radio=threading.RLock())
        agent._ap = ap
        monkeypatch.setattr(NetworkAgent, "_discover", staticmethod(lambda: {"wifi": (IFINDEX, IFACE)}))
        seen = []
        reload = mod.networkd.reload
        monkeypatch.setattr(mod.networkd, "reload",
                            lambda: (seen.append(_free_from_another_thread(ap.radio)), reload()))
        assert _static(agent, interface="wifi")["success"]
        assert seen == [False], "the radio was free while the file was being applied"
        assert _free_from_another_thread(ap.radio), "and is released afterwards"

    def test_a_transition_that_takes_the_radio_meanwhile_is_refused(self, rig, monkeypatch):
        class Ap:
            def __init__(self):
                self.radio = threading.RLock()
                self.looks = 0

            @property
            def active(self):
                # Idle at the first look, a start under way once the radio is held.
                self.looks += 1
                return self.looks > 1

        agent, networkd, path = rig
        agent._ap = Ap()
        monkeypatch.setattr(NetworkAgent, "_discover",
                            staticmethod(lambda: pytest.fail("discovery must not run")))
        with pytest.raises(mod.AccessPointActive):
            agent.connect_wifi("site", "passphrase")
        assert networkd.calls == [] and not path.exists()

    def test_a_wired_change_does_not_wait_for_the_radio(self, rig):
        agent, networkd, path = rig
        ap = SimpleNamespace(active=False, radio=threading.RLock())
        agent._ap = ap
        taken, release = threading.Event(), threading.Event()

        def hold():
            with ap.radio:
                taken.set()
                release.wait(5.0)

        threading.Thread(target=hold, daemon=True).start()
        assert taken.wait(1.0)
        outcome = {}
        worker = threading.Thread(target=lambda: outcome.update(_static(agent)))
        worker.start()
        worker.join(2.0)
        release.set()
        assert outcome.get("success"), "a wired change went through while the radio was held"
