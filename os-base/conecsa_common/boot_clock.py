# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: Apache-2.0

"""How old a buffered record is, on a device whose wall clock gets stepped.

The device has no RTC battery: it boots at a persisted floor and its
``CLOCK_REALTIME`` is stepped whenever the hub relays the time. A record
stamped with the wall clock before such a step and read after it looks older
or newer by the size of the correction — decades, on a first sync — and the
difference of two wall readings only cancels a *constant* offset.

Every buffered record therefore also carries the boot it was captured in
(``boot_id``) and the monotonic clock at capture, and its age is derived from
the best reference available when a page is built:

``monotonic``  captured in the running boot: ``mono_now - captured_mono``.
               Exact whatever happened to the wall clock in between.
``anchor``     captured in an earlier boot that left a *sync anchor* — a
               (monotonic, wall) pair noted while the hub was in contact, so
               the wall half is trustworthy. The record's true capture time
               is the anchor's wall time moved by the monotonic distance.
``wall``       neither applies (an earlier boot that never met the hub, or a
               row written before these columns existed): only the wall
               stamps are left, and the result is flagged — the consumer
               shows such a timestamp as uncertain.

CLOCK_MONOTONIC is one kernel clock shared by every container, it restarts
with the kernel, and the kernel's ``boot_id`` names each start.
"""
import math
import uuid
from typing import Optional, Tuple

BASIS_MONOTONIC = "monotonic"
BASIS_ANCHOR = "anchor"
BASIS_WALL = "wall"

_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
_cached_boot_id: Optional[str] = None


def boot_id() -> str:
    """The kernel's id for the running boot.

    Where the kernel does not expose one, a per-process id: records then look
    like another boot's after a restart, which degrades to an anchor or a
    flagged wall age — never to a wrong exact one.
    """
    global _cached_boot_id  # noqa: PLW0603 - read once per process
    if _cached_boot_id is None:
        try:
            with open(_BOOT_ID_PATH, encoding="ascii") as fh:
                _cached_boot_id = fh.read().strip() or None
        except OSError:
            _cached_boot_id = None
        if _cached_boot_id is None:
            _cached_boot_id = f"process-{uuid.uuid4()}"
    return _cached_boot_id


def record_age(record_boot: Optional[str], record_mono: Optional[float],
               record_wall: float, current_boot: str, mono_now: float,
               wall_now: float,
               anchor: Optional[Tuple[float, float]] = None) -> Tuple[float, str]:
    """``(age_seconds, basis)`` of a record at the moment a page is built.

    ``anchor`` is the ``(monotonic, wall)`` sync anchor of the record's boot,
    when one was kept. An age that comes out negative or non-finite on a
    better basis falls through to the next one; the wall age is returned as
    computed (the consumer clamps it) because it is flagged anyway.
    """
    if record_boot is not None and record_mono is not None:
        if record_boot == current_boot:
            age = mono_now - record_mono
            if math.isfinite(age) and age >= 0:
                return age, BASIS_MONOTONIC
        elif anchor is not None:
            anchor_mono, anchor_wall = anchor
            age = wall_now - (anchor_wall + (record_mono - anchor_mono))
            if math.isfinite(age) and age >= 0:
                return age, BASIS_ANCHOR
    return wall_now - record_wall, BASIS_WALL
