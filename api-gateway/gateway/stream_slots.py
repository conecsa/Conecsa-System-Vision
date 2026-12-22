# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""A cap on long-lived streams, so short requests always find a thread.

Waitress serves one request per task thread, and an SSE or MJPEG response
never returns: each open stream pins a thread for its lifetime. Without a
cap, enough previews, device screens and Node-RED subscriptions take every
thread, and the requests that keep the device usable — status and readiness
polls, the detections snapshot, configuration writes — queue behind streams
that never finish.

Streams therefore take a slot. There are ``WAITRESS_THREADS`` minus
``STREAM_RESERVED_THREADS`` of them; a stream asked for when none is free is
refused at once with ``503`` and ``Retry-After`` (stream clients reconnect by
themselves and the device UI falls back to polling), so the reserved threads
are only ever used by requests that end.
"""
import logging
import threading
from typing import Callable, Iterable, Iterator, Optional

from flask import Response

from .config import settings
from .helpers import _json_error

logger = logging.getLogger(__name__)

RETRY_AFTER_S = 5


def stream_capacity(threads: int, reserved: int) -> int:
    """Streams that may be open at once: never so many that fewer than one
    thread is left for short requests, and at least one whenever that leaves
    room. A single task thread leaves none: one stream would take the only
    thread and no request could be served again, so streaming is refused."""
    if threads <= 1:
        return 0
    return max(1, min(threads - 1, threads - max(1, reserved)))


class StreamSlots:
    """Counts open streams against a fixed capacity."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._open = 0
        self._lock = threading.Lock()

    @property
    def open(self) -> int:
        return self._open

    def acquire(self) -> bool:
        with self._lock:
            if self._open >= self.capacity:
                return False
            self._open += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._open = max(0, self._open - 1)


class _SlotStream:
    """A response body that gives its slot back exactly once: when the stream
    ends, when it raises, or when the server closes it (client gone) — also
    if it was never iterated, which a plain generator's ``finally`` misses."""

    def __init__(self, body: Iterable[bytes], slots: StreamSlots):
        self._body = iter(body)
        self._slots: Optional[StreamSlots] = slots
        self._peeked: Optional[bytes] = None

    def __iter__(self) -> Iterator[bytes]:
        return self

    def peek(self) -> bool:
        """Wait for the first chunk, keeping it for the reader; false when the
        body ended without one (its slot is then free)."""
        try:
            self._peeked = next(self)
        except StopIteration:
            return False
        return True

    def __next__(self) -> bytes:
        if self._peeked is not None:
            chunk, self._peeked = self._peeked, None
            return chunk
        try:
            return next(self._body)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        slots, self._slots = self._slots, None
        if slots is None:
            return
        try:
            close = getattr(self._body, "close", None)
            if callable(close):
                close()
        finally:
            slots.release()


slots = StreamSlots(stream_capacity(settings.WAITRESS_THREADS,
                                    settings.STREAM_RESERVED_THREADS))
if slots.capacity == 0:
    logger.warning("WAITRESS_THREADS=%d leaves no thread for streams: every SSE/MJPEG "
                   "request is refused with 503; set at least 2", settings.WAITRESS_THREADS)


def _unavailable(message: str) -> Response:
    resp = _json_error(message, 503)
    resp.headers["Retry-After"] = str(RETRY_AFTER_S)
    return resp


def stream_response(generate: Callable[[], Iterable], mimetype: str,
                    headers: Optional[dict] = None,
                    empty_message: str = "") -> Response:
    """A streaming ``Response`` over ``generate()``, or a 503 when every
    stream slot is taken. ``generate`` is only called once a slot is held.

    With ``empty_message``, the first chunk is waited for before answering and
    a body that ends without one is a 503 with that message: a browser retries
    an ``<img>`` that failed, not one whose stream ended empty."""
    if not slots.acquire():
        if slots.capacity == 0:
            message = "Streaming is unavailable: the gateway runs a single task thread"
        else:
            logger.warning("stream refused: all %d stream slots are in use", slots.capacity)
            message = "Too many open streams; retry shortly"
        return _unavailable(message)
    try:
        body = _SlotStream(generate(), slots)
    except BaseException:
        slots.release()
        raise
    if empty_message and not body.peek():
        return _unavailable(empty_message)
    resp = Response(body, mimetype=mimetype)  # type: ignore[arg-type]
    for key, value in (headers or {}).items():
        resp.headers[key] = value
    return resp
