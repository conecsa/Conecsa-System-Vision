# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Change ledger: every change of what is detected, kept until it is read.

A latest-value snapshot only shows the frame that happens to be the newest
when it is asked for. An object that crosses the picture between two polls is
drawn on the screen and never seen by the poller, and two equal objects in a
row look like one that stayed. The ledger is fed every finished frame instead
and files an entry whenever the breakdown — objects per class and area —
changes. A reader that remembers the last id it saw gets them all, in order.

An object that appears is filed with the frame that shows it first. One that
is gone is only filed once it has been gone for ``hold_s``: a detector loses
an object for a frame now and then, and without the hold every such gap would
make one object look like two.

All durations use the monotonic clock: the hub steps the wall clock.
"""
import secrets
import threading
import time
from collections import Counter, OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

# How long an object must be gone before its disappearance counts.
DEFAULT_HOLD_S = 0.1
# Entries kept for readers, and the newest of them that keep their frame (a
# camera-resolution array).
DEFAULT_CAPACITY = 64
DEFAULT_FRAME_CAPACITY = 4


def breakdown(detections: Iterable[Mapping[str, Any]]) -> Counter:
    """Objects per ``(class, area label)`` of the snapshot's detections."""
    return Counter((d.get("class_name") or "", (d.get("area") or {}).get("label"))
                   for d in detections)


class ChangeLedger:
    """Thread-safe log of detection changes (see the module docstring)."""

    def __init__(self, hold_s: float = DEFAULT_HOLD_S,
                 capacity: int = DEFAULT_CAPACITY,
                 frame_capacity: int = DEFAULT_FRAME_CAPACITY,
                 clock: Callable[[], float] = time.monotonic):
        self._hold = max(0.0, hold_s)
        self._capacity = max(1, capacity)
        self._frame_capacity = max(0, frame_capacity)
        self._clock = clock
        self._lock = threading.Lock()
        # Ids restart at 1 with the process; the epoch tells a reader so.
        self.epoch = secrets.token_hex(8)
        self._last_id = 0
        self._entries: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
        self._current: Counter = Counter()
        self._model = ""
        self._lost_since: Optional[float] = None

    def observe(self, counts: Counter, model: str,
                snapshot: Callable[[], Dict[str, Any]], processed: Any = None) -> bool:
        """Compare a finished frame with the state on file; True when it changed.

        ``snapshot`` builds the entry's body and is called only for a change.
        ``processed`` is the frame array, kept by reference for the newest
        entries. Called by one thread, the pipeline's finish stage.
        """
        same_model = model == self._model
        if counts == self._current and (same_model or not counts):
            self._model = model
            self._lost_since = None
            return False
        if same_model and counts <= self._current:
            # Nothing new, something missing: wait for it to come back.
            now = self._clock()
            if self._lost_since is None:
                self._lost_since = now
            if now - self._lost_since < self._hold:
                return False
        self._current, self._model, self._lost_since = Counter(counts), model, None
        body = snapshot()
        with self._lock:
            self._last_id += 1
            self._entries[self._last_id] = {
                "change_id": self._last_id, "snapshot": body,
                "processed": processed if counts else None}
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
            with_frame = [e for e in self._entries.values() if e["processed"] is not None]
            for entry in with_frame[:max(0, len(with_frame) - self._frame_capacity)]:
                entry["processed"] = None
        return True

    def results(self, after: int) -> List[Dict[str, Any]]:
        """The retained entries with ``change_id > after``, oldest first."""
        with self._lock:
            return [dict(entry) for i, entry in self._entries.items() if i > after]

    def latest_id(self) -> int:
        """The id of the newest change; 0 before any."""
        return self._last_id
