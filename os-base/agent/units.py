# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""
Start or stop a host systemd unit by name, over the system bus.

The agent cannot run anything on the host and does not try to: what it may
do is ask systemd for a unit the image already ships, by name, the way
``systemctl start`` would. The unit's own file says what it does.
"""
import logging
from typing import Callable

from jeepney import DBusAddress, new_method_call
from jeepney.io.blocking import open_dbus_connection

logger = logging.getLogger(__name__)

_MANAGER = DBusAddress(
    "/org/freedesktop/systemd1",
    bus_name="org.freedesktop.systemd1",
    interface="org.freedesktop.systemd1.Manager",
)


class UnitError(RuntimeError):
    """systemd refused, or the unit is not installed."""


def _job(method: str, unit: str, connect: Callable[[], object] | None) -> None:
    try:
        conn = (connect or (lambda: open_dbus_connection(bus="SYSTEM")))()
    except Exception as exc:  # noqa: BLE001
        raise UnitError(f"the host's system bus is not reachable: {exc}") from exc
    try:
        conn.send_and_get_reply(new_method_call(_MANAGER, method, "ss", (unit, "replace")))  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 - D-Bus errors of every kind, NoSuchUnit included
        raise UnitError(f"{method} {unit}: {exc}") from exc
    finally:
        try:
            conn.close()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def start_unit(unit: str, connect: Callable[[], object] | None = None) -> None:
    """``systemctl start``; a unit whose condition is not met counts as started."""
    _job("StartUnit", unit, connect)


def stop_unit(unit: str, connect: Callable[[], object] | None = None) -> None:
    """``systemctl stop``; an inactive unit is already stopped."""
    _job("StopUnit", unit, connect)
