# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""
The access point on the wired network (``AP_WIRED=1``): proxy ARP and forwarding.

A station that only needs the device is served by the isolated access-point
subnet. One that must also reach the wired network — a tablet writing to a
PLC on the LAN the device is cabled to — needs the device to stand between
the two, and a Linux bridge is not an option on this radio: with the
access-point link enslaved, the stations' EAPOL frames reach the bridge and
never the wpa_supplicant socket bound to the link, so no WPA2 handshake
completes. Instead the device *routes* with the kernel's proxy ARP, the
classic way to put wireless clients on an Ethernet segment:

* the access-point link takes the wired port's own address (without a prefix
  route of its own, so the wired port keeps the subnet) and serves DHCP
  leases from a small pool inside that subnet — the server listens on the
  radio only, so the LAN never sees it;
* one host route per pool address points at the radio, and IPv4 forwarding
  is on;
* proxy ARP on both links: the radio answers the stations' ARP for LAN hosts,
  the wired port answers the LAN's ARP for the stations.

All of it is networkd: the volatile access-point file carries the address,
the DHCP server, the routes, proxy ARP and forwarding; the wired port's
managed file gains ``IPv4ProxyARP=yes`` and ``IPForward=ipv4``
(``prepare_port``, at agent start, undone by ``release_port`` when the mode
is off), with the same transaction-and-rollback as any other network change.
The packet filter is the one piece outside networkd: Docker keeps the host's
``FORWARD`` chain on ``DROP``, so the image ships a host unit,
``conecsa-ap-forwarding.service``, that accepts the radio/wired-port pairs in
``DOCKER-USER`` while the flag file ``FLAG_PATH`` exists. The agent writes the
flag (and removes it) with the setting and asks systemd to start (or stop)
that unit by name; at boot the unit reads the flag by itself, so the rules
come back with no help from the agent.
"""
import ipaddress
import logging
import os
import time
from functools import partial
from typing import Callable

from conecsa_common.atomic import atomic_write_bytes, fsync_dir

from . import networkd, units
from .network_agent import MANAGED_PREFIX, NETWORKD_DIR

logger = logging.getLogger(__name__)

# Read by the host unit at boot (ConditionPathExists) and written here with
# the setting; the directory is the persistent one the access point state uses.
FLAG_PATH = "/var/lib/conecsa/ap-wired"
FORWARDING_UNIT = "conecsa-ap-forwarding.service"
PROXY_ARP_LINE = "IPv4ProxyARP=yes"
FORWARD_LINE = "IPForward=ipv4"
PORT_LINES = [PROXY_ARP_LINE, FORWARD_LINE]
_READY_TIMEOUT_S = 15.0
_POLL_S = 0.5
_FACTORY_DEFAULT = ["DHCP=yes", "LinkLocalAddressing=ipv4"]


class WiredApError(RuntimeError):
    """The wired port could not be prepared or released; the previous file is back."""


def wired_enabled(env=os.environ) -> bool:
    """``AP_WIRED`` asks for the access point on the wired network."""
    return str(env.get("AP_WIRED", "")).strip().lower() in ("1", "true", "yes")


def network_path(iface: str, networkd_dir: str = NETWORKD_DIR) -> str:
    return os.path.join(networkd_dir, f"{MANAGED_PREFIX}{iface}.network")


# ── the wired port ───────────────────────────────────────────────────────────

def prepare_port(links: dict[str, tuple[int, str]], networkd_dir: str = NETWORKD_DIR,
                 now: Callable[[], float] = time.monotonic, flag_path: str = FLAG_PATH,
                 start_unit: Callable[[str], None] = units.start_unit) -> None:
    """Have the wired port answer ARP for the stations and forward (``PORT_LINES``),
    and the host let the stations' packets through (the flag and the unit).

    The port's managed file gains the lines, or is created from the factory
    default with them; a port that already has them is left alone. The flag
    is always written and the unit always asked for: both are idempotent, and
    a host without the unit is reported, not fatal — the radio side still
    works and the stations reach the device itself.
    """
    port = links.get("wired")
    if not port:
        raise WiredApError("No wired port")
    ifindex, name = port
    path = network_path(name, networkd_dir)
    body = _network_body(_read(path))
    missing = [line for line in PORT_LINES if line not in body]
    if missing:
        _transaction({path: _render(name, body + missing)}, ifindex,
                     "preparing the wired port for the access point", now)
        logger.info("wired port %s answers ARP for the access point's stations and forwards", name)
    atomic_write_bytes(flag_path, b"", mode=0o644)
    try:
        start_unit(FORWARDING_UNIT)
    except units.UnitError as exc:
        logger.warning("%s could not be started (%s): the host image must ship it, or the stations "
                       "will not get past the device", FORWARDING_UNIT, exc)


def release_port(links: dict[str, tuple[int, str]], networkd_dir: str = NETWORKD_DIR,
                 now: Callable[[], float] = time.monotonic, flag_path: str = FLAG_PATH,
                 stop_unit: Callable[[str], None] = units.stop_unit) -> None:
    """Undo ``prepare_port``: the flag and the rules go first, then the port's lines."""
    try:
        os.unlink(flag_path)
    except FileNotFoundError:
        pass
    else:
        fsync_dir(os.path.dirname(os.path.abspath(flag_path)))
        try:
            stop_unit(FORWARDING_UNIT)
        except units.UnitError as exc:
            logger.warning("%s could not be stopped: %s", FORWARDING_UNIT, exc)
    port = links.get("wired")
    if not port:
        return
    ifindex, name = port
    path = network_path(name, networkd_dir)
    current = _read(path)
    if current is None:
        return
    body = [line for line in _network_body(current) if line not in PORT_LINES]
    if body == _network_body(current):
        return
    _transaction({path: None if body == _FACTORY_DEFAULT else _render(name, body)}, ifindex,
                 "releasing the wired port", now)
    logger.info("wired port %s no longer answers ARP for stations nor forwards", name)


# ── the access point's side ──────────────────────────────────────────────────

def wired_address(link: dict) -> tuple[str, int] | None:
    """The wired port's address on its network: a configured one, never link-local."""
    for ip, prefix in networkd.ipv4_addresses(link):
        if not ip.startswith("169.254."):
            return ip, prefix
    return None


def pool_routes(address: str, prefix: int, offset: int, size: int) -> list[str]:
    """One ``/32`` destination per address the DHCP server may lease, so the
    kernel sends to those over the radio and the wired port proxies ARP for them."""
    network = ipaddress.ip_interface(f"{address}/{prefix}").network
    last = min(offset + size, network.num_addresses - 2)
    return [f"{network[i]}/32" for i in range(offset, last + 1)]


# ── pieces ───────────────────────────────────────────────────────────────────

def _transaction(writes: dict[str, bytes | None], ifindex: int, what: str,
                 now: Callable[[], float]) -> None:
    """Write the file, apply it, and insist on the port keeping an address.

    Any failure — a write, networkd refusing, or no address in time — puts the
    previous file back and applies it again before the error is raised.
    """
    previous = {path: _read(path) for path in writes}
    try:
        for path, data in writes.items():
            _put(path, data)
        networkd.reload()
        networkd.reconfigure_link(ifindex)
        if not _await(lambda: bool(_ipv4(ifindex)), now):
            raise WiredApError(f"no IPv4 address within {int(_READY_TIMEOUT_S)} s")
    except Exception as exc:  # noqa: BLE001 - every failure restores the file
        logger.error("%s failed: %s; restoring the previous network file", what, exc)
        for path, data in previous.items():
            try:
                _put(path, data)
            except OSError as err:
                logger.error("could not restore %s: %s", path, err)
        steps: list[tuple[str, Callable[[], None]]] = [
            ("reload", networkd.reload), ("reconfigure", partial(networkd.reconfigure_link, ifindex)),
        ]
        for step, action in steps:
            try:
                action()
            except Exception as err:  # noqa: BLE001
                logger.error("networkd %s while restoring failed: %s", step, err)
        raise WiredApError(f"{what} failed: {exc}; the previous network file was restored") from exc


def _await(ready: Callable[[], bool], now: Callable[[], float]) -> bool:
    deadline = now() + _READY_TIMEOUT_S
    while True:
        if ready():
            return True
        if now() >= deadline:
            return False
        time.sleep(_POLL_S)


def _ipv4(ifindex: int) -> list[tuple[str, int]]:
    """The link's IPv4 addresses, link-local included; none when it cannot be read."""
    try:
        return networkd.ipv4_addresses(networkd.describe_link(ifindex))
    except Exception:  # noqa: BLE001
        return []


def _network_body(managed: bytes | None) -> list[str]:
    """The ``[Network]`` lines of a managed file, or the factory default (stock
    ``20-wired.network``: DHCP with an IPv4 link-local fallback)."""
    if managed is None:
        return list(_FACTORY_DEFAULT)
    body: list[str] = []
    inside = False
    for raw in managed.decode("utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("["):
            inside = line == "[Network]"
            continue
        if inside and line and not line.startswith("#"):
            body.append(line)
    return body or list(_FACTORY_DEFAULT)


def _render(iface: str, body: list[str]) -> bytes:
    return ("\n".join(["[Match]", f"Name={iface}", "", "[Network]", *body]) + "\n").encode()


def _read(path: str) -> bytes | None:
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def _put(path: str, data: bytes | None) -> None:
    """Replace or remove a networkd file durably; readable by networkd's own user."""
    if data is None:
        try:
            os.unlink(path)
        except FileNotFoundError:
            return
        fsync_dir(os.path.dirname(os.path.abspath(path)))
        return
    atomic_write_bytes(path, data, mode=0o644)
