# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Trigger ledger: one correlated result per trigger.

A *trigger* is a request for "the next inference": the detection trigger being
enabled, or the GPIO trigger input going high. A latest-value snapshot cannot
answer it — the result a poller sees may belong to a frame admitted before the
trigger, and a second trigger overwrites the first. The ledger gives every
trigger an id and follows it through the pipeline instead:

    open()      a trigger fired → a new id, waiting for a frame
    mark()      stage A, right after the GPIO gate: the newest id this frame
                may answer (a frame checked before a trigger never answers it)
    admit()     stage A, at hand-off: the frame takes the waiting ids up to
                its mark and carries them through inference
    complete()  stage C: the frame finished → its result resolves those ids
    release()   the frame was dropped → its ids wait for the next frame

A trigger no frame answered within ``timeout_s`` (detection stopped, the other
gate closed) resolves as ``expired`` — every id ends in exactly one entry.
Resolved entries are kept in a bounded window and read with a cursor
(``results(after)``), in id order and never past an unresolved id, so a
reader that remembers the last id it saw neither skips nor repeats one.

All durations use the monotonic clock: the hub steps the wall clock.
"""
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

STATUS_OK = "ok"
STATUS_EXPIRED = "expired"

# A trigger waits this long for a frame to finish before it expires.
DEFAULT_TIMEOUT_S = 5.0
# Resolved entries kept for readers, and triggers that may wait at once.
DEFAULT_CAPACITY = 64
# Newest resolved entries that keep their frames (camera-resolution arrays).
DEFAULT_FRAME_CAPACITY = 4


@dataclass
class _Open:
    source: str
    deadline: float
    in_flight: bool = False


class TriggerLedger:
    """Thread-safe trigger → result correlation (see the module docstring)."""

    def __init__(self, timeout_s: float = DEFAULT_TIMEOUT_S,
                 capacity: int = DEFAULT_CAPACITY,
                 frame_capacity: int = DEFAULT_FRAME_CAPACITY,
                 clock: Callable[[], float] = time.monotonic):
        self._timeout = timeout_s
        self._capacity = max(1, capacity)
        self._frame_capacity = max(0, frame_capacity)
        self._clock = clock
        self._lock = threading.Lock()
        # Ids restart at 1 with the process; the epoch tells a reader so.
        self.epoch = secrets.token_hex(8)
        self._last_id = 0
        self._open: "OrderedDict[int, _Open]" = OrderedDict()
        self._resolved: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()

    # ── producers ──

    def open(self, source: str) -> int:
        """Register a trigger and return its id."""
        with self._lock:
            self._sweep()
            self._last_id += 1
            trigger_id = self._last_id
            self._open[trigger_id] = _Open(source, self._clock() + self._timeout)
            # Bounded: the oldest waiting trigger gives way.
            while len(self._open) > self._capacity:
                oldest = next(iter(self._open))
                self._resolve(oldest, self._open.pop(oldest).source, STATUS_EXPIRED)
            return trigger_id

    def mark(self) -> int:
        """The newest id allocated so far (lock-free; per-frame hot path)."""
        return self._last_id

    def admit(self, mark: int) -> Tuple[int, ...]:
        """Hand the waiting triggers with ``id <= mark`` to a frame."""
        if not self._open:  # hot path: nothing waiting
            return ()
        with self._lock:
            self._sweep()
            taken = tuple(i for i, entry in self._open.items()
                          if i <= mark and not entry.in_flight)
            for i in taken:
                self._open[i].in_flight = True
            return taken

    def release(self, ids: Iterable[int]) -> None:
        """The frame carrying ``ids`` was dropped: they wait for the next one."""
        if not ids:
            return
        with self._lock:
            for i in ids:
                entry = self._open.get(i)
                if entry is not None:
                    entry.in_flight = False
            self._sweep()

    def complete(self, ids: Iterable[int], snapshot: Dict[str, Any],
                 processed: Any = None, raw: Any = None) -> None:
        """The frame carrying ``ids`` finished: ``snapshot`` is their result.

        ``processed``/``raw`` are the frame arrays, kept by reference for the
        newest entries only. An id past its deadline expires here, whether or
        not anything swept it before: the outcome of a trigger depends on when
        its frame finished, never on who happened to read the ledger meanwhile.
        """
        if not ids:
            return
        with self._lock:
            self._sweep()
            for i in ids:
                entry = self._open.pop(i, None)
                if entry is not None:
                    self._resolve(i, entry.source, STATUS_OK, snapshot, processed, raw)

    # ── readers ──

    def results(self, after: int) -> List[Dict[str, Any]]:
        """Resolved entries with ``id > after``, in id order.

        Stops before the first unresolved id, so a reader advancing its cursor
        to the last id returned never skips a trigger still in the pipeline.
        Each entry: ``trigger_id``, ``source``, ``status`` and — when ``ok`` —
        ``snapshot`` plus the ``processed``/``raw`` arrays while retained.
        """
        with self._lock:
            self._sweep()
            limit = min(self._open) if self._open else self._last_id + 1
            return [dict(entry) for i, entry in sorted(self._resolved.items())
                    if after < i < limit]

    def latest_id(self) -> int:
        """The newest id allocated (resolved or not); 0 before any trigger."""
        return self._last_id

    # ── internals (caller holds the lock) ──

    def _sweep(self) -> None:
        if not self._open:
            return
        now = self._clock()
        for i in [i for i, entry in self._open.items() if now >= entry.deadline]:
            self._resolve(i, self._open.pop(i).source, STATUS_EXPIRED)

    def _resolve(self, trigger_id: int, source: str, status: str,
                 snapshot: Optional[Dict[str, Any]] = None,
                 processed: Any = None, raw: Any = None) -> None:
        self._resolved[trigger_id] = {
            "trigger_id": trigger_id, "source": source, "status": status,
            "snapshot": snapshot, "processed": processed, "raw": raw,
        }
        while len(self._resolved) > self._capacity:
            self._resolved.popitem(last=False)
        # Only the newest entries keep their frames.
        with_frames = [e for e in self._resolved.values() if e["processed"] is not None
                       or e["raw"] is not None]
        for entry in with_frames[:max(0, len(with_frames) - self._frame_capacity)]:
            entry["processed"] = None
            entry["raw"] = None
