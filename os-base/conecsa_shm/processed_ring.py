# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: Apache-2.0

"""Processed-frame shared-memory ring (inference-service → api-gateway).

The inference pipeline produces ONE encoded JPEG per processed camera frame
(~45 fps). The headless inference-service publishes it here; the api-gateway
fans it out to MJPEG clients without the frames crossing gRPC. Single producer
(the encode stage), many readers (the gateway's processed feed), latest-wins.

Mirrors the camera ring's seqlock protocol (header version 4; the processed
layout is unchanged since version 2, the number moves with the camera ring so
one deploy carries both): ``write_seq``
is an odd/even generation counter — the writer bumps it odd, writes the
inactive slot and its metadata, then bumps it even; readers copy under an
even seq and accept only when a re-read shows it unchanged, retrying a torn
copy. Both ends are Python, so the header is our own (little-endian); the
memory-order contract is aligned accesses plus the double-read validation —
never remove the re-check.

Viewers hold the sequence of the last frame they got, so it must never go
back. A restarted producer continues the counter of the segment it finds and
replaces a segment it cannot reuse (another slot size or version) with a new
file; a reader notices the new file and offsets its counter past everything
handed out before. The segment lives in ``/dev/shm`` and is shared
across containers via the same ``ipc:`` namespace as the camera ring.
"""
import logging
import mmap
import os
import struct
import threading
import time
from typing import NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)


def _default_name() -> str:
    """Segment name from ``PROCESSED_SHM_NAME`` (default ``conecsa_processed_shm``)."""
    return os.environ.get("PROCESSED_SHM_NAME", "conecsa_processed_shm")


def _default_slot_bytes() -> int:
    """Per-slot size from ``PROCESSED_SHM_SLOT_BYTES`` (default 4 MiB).

    A frame larger than a slot is dropped, which freezes the processed feed.
    4 MiB holds a quality-85 JPEG of a busy 2560x1440 IP camera mosaic (the
    2x2 grid at the default cell size) with room to spare; the reader takes
    the size from the header, so only the writer reads this.
    """
    return int(os.environ.get("PROCESSED_SHM_SLOT_BYTES", str(4 << 20)))  # 4 MiB/slot


SLOTS = 2
MAGIC = 0xC04E5A02
# Version 2 = the seqlock publication protocol (see the module docstring). The
# layout is unchanged since, but the version moves with the camera ring (4) so
# one deploy carries both.
VERSION = 4
HEADER_SIZE = 64

# Torn reads are rare (the writer's window is one slice assignment); a few
# retries with a short pause outlasts it without spinning.
_READ_RETRIES = 4
_RETRY_PAUSE_S = 0.0005

_OFF_MAGIC = 0          # u32
_OFF_VERSION = 4        # u32
_OFF_SLOT_BYTES = 8     # u32
_OFF_ACTIVE_SLOT = 12   # u32
_OFF_FRAME_SIZE = 16    # u32
_OFF_WRITE_SEQ = 24     # u64 (8-byte aligned)


def _path(name: str) -> str:
    """Absolute ``/dev/shm`` path for a segment *name*."""
    return f"/dev/shm/{name}"


class ProcessedFrameWriter:
    """Single-producer writer (the pipeline encode stage)."""

    def __init__(self, shm_name: Optional[str] = None, slot_bytes: Optional[int] = None):
        self._name = shm_name or _default_name()
        self._slot_bytes = slot_bytes or _default_slot_bytes()
        path = _path(self._name)
        reused = self._reuse(path)
        self._mm = reused if reused is not None else self._create(path)
        # Continue the counter; a window left open by a crash (odd) is closed.
        # The frame of the previous run is not served as if it were new.
        seq = struct.unpack_from("<Q", self._mm, _OFF_WRITE_SEQ)[0]
        self._seq = seq + (seq & 1)
        struct.pack_into("<I", self._mm, _OFF_FRAME_SIZE, 0)
        struct.pack_into("<Q", self._mm, _OFF_WRITE_SEQ, self._seq)
        self._warned = False
        logger.info("[ProcessedSHM] %s %s (%d slots x %d bytes)",
                    "reusing" if reused is not None else "created",
                    path, SLOTS, self._slot_bytes)

    def _reuse(self, path: str) -> Optional[mmap.mmap]:
        """Map the segment a previous producer left, or ``None`` when there is
        none with exactly this layout."""
        total = HEADER_SIZE + SLOTS * self._slot_bytes
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError:
            return None
        try:
            if os.fstat(fd).st_size != total:
                return None
            mm = mmap.mmap(fd, total)
        finally:
            os.close(fd)
        header = struct.unpack_from("<III", mm, _OFF_MAGIC)
        active = struct.unpack_from("<I", mm, _OFF_ACTIVE_SLOT)[0]
        if header != (MAGIC, VERSION, self._slot_bytes) or active >= SLOTS:
            mm.close()
            return None
        return mm

    def _create(self, path: str) -> mmap.mmap:
        """Create the segment as a new file.

        Never resized in place: a reader still maps the old one, and touching
        pages cut off a mapping kills the process.
        """
        total = HEADER_SIZE + SLOTS * self._slot_bytes
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o660)
        try:
            os.ftruncate(fd, total)
            mm = mmap.mmap(fd, total)
        finally:
            os.close(fd)
        # The magic last: readers skip a header without it.
        struct.pack_into("<II", mm, _OFF_VERSION, VERSION, self._slot_bytes)
        struct.pack_into("<I", mm, _OFF_MAGIC, MAGIC)
        return mm

    def publish(self, jpg: bytes) -> None:
        """Publish the latest JPEG. Best-effort: never raises into the hot path."""
        try:
            n = len(jpg)
            if n > self._slot_bytes:
                if not self._warned:
                    logger.warning("[ProcessedSHM] frame %d > slot %d; dropping (logged once)",
                                   n, self._slot_bytes)
                    self._warned = True
                return
            # Seqlock write: odd = publication open, even = published.
            struct.pack_into("<Q", self._mm, _OFF_WRITE_SEQ, self._seq + 1)
            active = struct.unpack_from("<I", self._mm, _OFF_ACTIVE_SLOT)[0]
            write_slot = 1 - active
            base = HEADER_SIZE + write_slot * self._slot_bytes
            self._mm[base:base + n] = jpg
            struct.pack_into("<I", self._mm, _OFF_FRAME_SIZE, n)
            struct.pack_into("<I", self._mm, _OFF_ACTIVE_SLOT, write_slot)
            self._seq += 2
            struct.pack_into("<Q", self._mm, _OFF_WRITE_SEQ, self._seq)
        except Exception as exc:  # noqa: BLE001 - never break the pipeline
            logger.debug("[ProcessedSHM] publish failed: %s", exc)

    def close(self) -> None:
        """Unmap the segment (best-effort)."""
        try:
            self._mm.close()
        except Exception:  # noqa: BLE001
            pass


class _Mapping(NamedTuple):
    """One mapped segment and what turns its counter into handed-out seqs."""

    mm: mmap.mmap
    slot_bytes: int
    identity: Tuple[int, int]
    seq_offset: int


class ProcessedFrameReader:
    """Multi-consumer reader (the gateway processed-feed fan-out).

    One instance serves every viewer thread: the mapping is swapped as a whole
    under a lock and each read works on the one it started with.
    """

    def __init__(self, shm_name: Optional[str] = None):
        self._name = shm_name or _default_name()
        self._lock = threading.Lock()
        self._map: Optional[_Mapping] = None
        # Offset of the next mapping, past every seq handed out so far.
        self._next_offset = 0
        # The file last refused for its magic/version: logged once.
        self._rejected: Optional[Tuple[int, int]] = None
        self._current()

    def _current(self) -> Optional[_Mapping]:
        """The live segment's mapping, (re)mapped when the producer replaced
        the file; ``None`` while there is none."""
        path = _path(self._name)
        try:
            stat = os.stat(path)
            identity = (stat.st_dev, stat.st_ino)
        except OSError:
            identity = None
        with self._lock:
            mapped = self._map
            if mapped is not None and mapped.identity != identity:
                # Not closed: another viewer may be copying from it. Its last
                # reference frees it.
                last = mapped.seq_offset + struct.unpack_from(
                    "<Q", mapped.mm, _OFF_WRITE_SEQ)[0]
                self._next_offset = last + (last & 1) + 2
                self._map = mapped = None
                logger.info("[ProcessedSHM] %s was replaced by the producer; remapping", path)
            if mapped is None and identity is not None:
                self._map = mapped = self._open(path)
            return mapped

    def _open(self, path: str) -> Optional[_Mapping]:
        """Map the segment read-only, validating magic/version; ``None`` while
        the producer has not finished creating it."""
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                stat = os.fstat(fd)
                if stat.st_size < HEADER_SIZE:
                    return None
                mm = mmap.mmap(fd, stat.st_size, prot=mmap.PROT_READ)
            finally:
                os.close(fd)  # a mapping outlives its descriptor
            magic, version, slot_bytes = struct.unpack_from("<III", mm, _OFF_MAGIC)
            if magic == 0:
                mm.close()  # sized, header not written yet
                return None
            identity = (stat.st_dev, stat.st_ino)
            if magic != MAGIC or version != VERSION:
                mm.close()
                if identity != self._rejected:
                    self._rejected = identity
                    logger.warning("[ProcessedSHM] bad magic/version on %s", path)
                return None
            return _Mapping(mm, slot_bytes, identity, self._next_offset)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[ProcessedSHM] reader open failed: %s", exc)
            return None

    def is_available(self) -> bool:
        """True while the producer's segment is mapped."""
        return self._current() is not None

    def get_latest(self, last_seq: int) -> Optional[Tuple[bytes, int]]:
        """Return ``(jpeg, seq)`` for the newest frame if ``seq > last_seq``.

        ``seq`` keeps increasing across producer restarts.
        """
        mapped = self._current()
        if mapped is None:
            return None
        mm, slot_bytes, _identity, offset = mapped
        try:
            for _ in range(_READ_RETRIES):
                raw_seq = struct.unpack_from("<Q", mm, _OFF_WRITE_SEQ)[0]
                if raw_seq & 1:
                    # Publication in flight.
                    time.sleep(_RETRY_PAUSE_S)
                    continue
                if offset + raw_seq <= last_seq:
                    return None
                active = struct.unpack_from("<I", mm, _OFF_ACTIVE_SLOT)[0]
                size = struct.unpack_from("<I", mm, _OFF_FRAME_SIZE)[0]
                if size == 0:
                    return None  # nothing published since the producer started
                if active >= SLOTS or size > slot_bytes:
                    time.sleep(_RETRY_PAUSE_S)
                    continue
                base = HEADER_SIZE + active * slot_bytes
                jpg = bytes(mm[base:base + size])
                if struct.unpack_from("<Q", mm, _OFF_WRITE_SEQ)[0] != raw_seq:
                    # Torn: the writer lapped us while we copied.
                    continue
                return jpg, offset + raw_seq
            return None
        except Exception as exc:  # noqa: BLE001
            logger.debug("[ProcessedSHM] read failed: %s", exc)
            return None

    def close(self) -> None:
        """Unmap the segment if it was open."""
        with self._lock:
            mapped, self._map = self._map, None
        if mapped is not None:
            mapped.mm.close()
