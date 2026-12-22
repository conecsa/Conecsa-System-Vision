# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""The wired port's side of the access point on the wired network.

Runs the real ``wired_ap`` module against a temp networkd directory and a
fake networkd whose port keeps, or loses, its address after a reconfigure.
No sockets, no D-Bus.
"""
from pathlib import Path

import pytest
from agent import wired_ap as mod
from agent.units import UnitError
from agent.wired_ap import WiredApError, pool_routes, prepare_port, release_port, wired_address

PORT = (2, "enP8p1s0")
STATIC = "[Match]\nName=enP8p1s0\n\n[Network]\nDHCP=no\nAddress=192.168.10.20/24\nGateway=192.168.10.1\n"
PREPARED = STATIC + "IPv4ProxyARP=yes\nIPForward=ipv4\n"


def ipv4(text):
    return [int(b) for b in text.split(".")]


def addr(text, prefix=24, source="static"):
    return {"Family": 2, "Address": ipv4(text), "PrefixLength": prefix, "ConfigSource": source}


class FakeNetworkd:
    def __init__(self):
        self.addresses = [addr("192.168.10.20")]
        self.loses_address = False
        self.calls: list[object] = []
        self.fail_reload = False

    def describe_link(self, ifindex):
        assert ifindex == PORT[0]
        return {"CarrierState": "carrier", "Addresses": [] if self.loses_address else self.addresses}

    def reload(self):
        self.calls.append("reload")
        if self.fail_reload:
            self.fail_reload = False
            raise RuntimeError("networkd: Reload failed")

    def reconfigure_link(self, ifindex):
        self.calls.append(("reconfigure", ifindex))


@pytest.fixture
def rig(monkeypatch, tmp_path: Path):
    networkd = FakeNetworkd()
    for name in ("describe_link", "reload", "reconfigure_link"):
        monkeypatch.setattr(mod.networkd, name, getattr(networkd, name))
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    clock = {"t": 1000.0}

    def now():
        clock["t"] += 1.0
        return clock["t"]

    return networkd, tmp_path, now


def read(directory: Path):
    path = directory / f"10-conecsa-{PORT[1]}.network"
    return path.read_text() if path.exists() else None


LINKS = {"wired": PORT, "wifi": (3, "wlP1p1s0")}
UNIT_CALLS: list[tuple[str, str]] = []


@pytest.fixture(autouse=True)
def _units():
    UNIT_CALLS.clear()


def flag(tmp_path: Path) -> Path:
    return tmp_path / "state" / "ap-wired"


def prep(links, tmp_path, now, start_unit=lambda unit: UNIT_CALLS.append(("start", unit))):
    return prepare_port(links, str(tmp_path), now, flag_path=str(flag(tmp_path)), start_unit=start_unit)


def rel(links, tmp_path, now):
    return release_port(links, str(tmp_path), now, flag_path=str(flag(tmp_path)),
                        stop_unit=lambda unit: UNIT_CALLS.append(("stop", unit)))


class TestPrepare:
    def test_a_static_port_gains_proxy_arp_and_forwarding(self, rig):
        networkd, tmp_path, now = rig
        (tmp_path / f"10-conecsa-{PORT[1]}.network").write_text(STATIC)
        prep(LINKS, tmp_path, now)
        assert read(tmp_path) == PREPARED
        assert (tmp_path / f"10-conecsa-{PORT[1]}.network").stat().st_mode & 0o777 == 0o644
        assert networkd.calls == ["reload", ("reconfigure", PORT[0])]

    def test_a_port_on_the_factory_default_gets_a_managed_file(self, rig):
        networkd, tmp_path, now = rig
        prep(LINKS, tmp_path, now)
        assert read(tmp_path) == ("[Match]\nName=enP8p1s0\n\n[Network]\nDHCP=yes\nLinkLocalAddressing=ipv4\n"
                                  "IPv4ProxyARP=yes\nIPForward=ipv4\n")

    def test_a_prepared_port_is_left_alone_but_the_host_is_still_asked(self, rig):
        networkd, tmp_path, now = rig
        (tmp_path / f"10-conecsa-{PORT[1]}.network").write_text(PREPARED)
        prep(LINKS, tmp_path, now)
        assert networkd.calls == [] and read(tmp_path) == PREPARED
        assert flag(tmp_path).exists() and UNIT_CALLS == [("start", "conecsa-ap-forwarding.service")]

    def test_the_flag_and_the_unit_follow_a_prepared_port(self, rig):
        _networkd, tmp_path, now = rig
        prep(LINKS, tmp_path, now)
        assert flag(tmp_path).exists() and flag(tmp_path).stat().st_mode & 0o777 == 0o644
        assert UNIT_CALLS == [("start", "conecsa-ap-forwarding.service")]

    def test_a_host_without_the_unit_is_a_warning_not_a_failure(self, rig, caplog):
        _networkd, tmp_path, now = rig

        def missing(unit):
            raise UnitError(f"StartUnit {unit}: NoSuchUnit")
        prep(LINKS, tmp_path, now, start_unit=missing)
        assert flag(tmp_path).exists()
        assert any("must ship it" in rec.message for rec in caplog.records)

    def test_a_port_that_loses_its_address_leaves_no_flag(self, rig):
        networkd, tmp_path, now = rig
        networkd.loses_address = True
        with pytest.raises(WiredApError):
            prep(LINKS, tmp_path, now)
        assert not flag(tmp_path).exists() and UNIT_CALLS == []

    def test_a_port_that_loses_its_address_gets_its_file_back(self, rig):
        networkd, tmp_path, now = rig
        (tmp_path / f"10-conecsa-{PORT[1]}.network").write_text(STATIC)
        networkd.loses_address = True
        with pytest.raises(WiredApError, match="no IPv4 address"):
            prep(LINKS, tmp_path, now)
        assert read(tmp_path) == STATIC
        assert networkd.calls == ["reload", ("reconfigure", PORT[0]), "reload", ("reconfigure", PORT[0])]

    def test_networkd_refusing_the_reload_leaves_no_file_of_ours(self, rig):
        networkd, tmp_path, now = rig
        networkd.fail_reload = True
        with pytest.raises(WiredApError, match="Reload failed"):
            prep(LINKS, tmp_path, now)
        assert read(tmp_path) is None

    def test_without_a_wired_port_there_is_nothing_to_prepare(self, rig):
        _networkd, tmp_path, now = rig
        with pytest.raises(WiredApError, match="No wired port"):
            prepare_port({"wifi": (3, "wlP1p1s0")}, str(tmp_path), now)


class TestRelease:
    def test_the_lines_come_off_a_static_port_after_the_flag_and_the_unit(self, rig):
        networkd, tmp_path, now = rig
        (tmp_path / f"10-conecsa-{PORT[1]}.network").write_text(PREPARED)
        prep(LINKS, tmp_path, now)
        UNIT_CALLS.clear()
        rel(LINKS, tmp_path, now)
        assert read(tmp_path) == STATIC
        assert not flag(tmp_path).exists() and UNIT_CALLS == [("stop", "conecsa-ap-forwarding.service")]
        assert networkd.calls == ["reload", ("reconfigure", PORT[0])]

    def test_a_factory_default_port_goes_back_to_the_stock_file(self, rig):
        networkd, tmp_path, now = rig
        prep(LINKS, tmp_path, now)
        rel(LINKS, tmp_path, now)
        assert read(tmp_path) is None

    def test_nothing_to_release_is_nothing_done(self, rig):
        networkd, tmp_path, now = rig
        rel(LINKS, tmp_path, now)
        assert UNIT_CALLS == [], "no flag, so the unit is not even asked to stop"
        (tmp_path / f"10-conecsa-{PORT[1]}.network").write_text(STATIC)
        rel(LINKS, tmp_path, now)
        assert networkd.calls == [] and read(tmp_path) == STATIC


def test_the_wired_address_is_a_configured_one_never_link_local():
    link = {"Addresses": [addr("169.254.7.7", 16, "ipv4ll"), addr("192.168.10.20", 24, "DHCPv4")]}
    assert wired_address(link) == ("192.168.10.20", 24)
    assert wired_address({"Addresses": [addr("169.254.7.7", 16, "ipv4ll")]}) is None
    assert wired_address({}) is None


def test_pool_routes_cover_every_lease_and_stop_at_the_subnet():
    routes = pool_routes("192.168.10.20", 24, 10, 20)
    assert routes[0] == "192.168.10.10/32" and routes[-1] == "192.168.10.30/32" and len(routes) == 21
    # A tiny subnet: the pool is cut at the last host, never the broadcast.
    assert pool_routes("10.0.0.1", 29, 2, 20) == ["10.0.0.2/32", "10.0.0.3/32", "10.0.0.4/32",
                                                   "10.0.0.5/32", "10.0.0.6/32"]


@pytest.mark.parametrize("value,enabled", [("1", True), ("true", True), (" Yes ", True), ("", False),
                                           ("0", False), ("no", False)])
def test_the_setting_is_read_like_the_other_flags(value, enabled):
    assert mod.wired_enabled({"AP_WIRED": value}) is enabled
