# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Per-frame media fan-out — POSIX SHM, never gRPC.

Two rings, both shared with the gateway via the `ipc:` namespace:
  - camera ring (produced by the Rust webcam-server) → raw MJPEG feed; with the
    IP camera source, the per-camera rings composed into the mosaic instead
    (`conecsa_shm.mosaic.CameraFrameSource`);
  - processed ring (produced by inference-service's encode stage) → detection-overlaid
    MJPEG feed.

The ring layouts live in the shared `conecsa_shm` package (in conecsa-os-base:base);
this module only owns the MJPEG fan-out. Each HTTP client gets its own generator
that polls the latest slot lock-free (single-producer / multi-consumer,
latest-wins), so many simultaneous viewers fan out from one capture.
"""
import logging
import time

import cv2
import numpy as np
from conecsa_shm.camera_ring import CameraRingReader
from conecsa_shm.mosaic import CameraFrameSource
from conecsa_shm.processed_ring import ProcessedFrameReader
from conecsa_shm.stereo import combine_stereo

from .config import settings

logger = logging.getLogger(__name__)


def format_mjpeg_frame(jpg: bytes) -> bytes:
    """Wrap JPEG bytes in a multipart/x-mixed-replace boundary part."""
    return (b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")


# Module-level readers (the mmaps are shared/lock-free, safe across threads).
# CameraRingReader.get_latest() returns a ready-to-stream JPEG (RAW frames are
# encoded); read-only since the gateway never pushes camera config.
_camera = CameraFrameSource(
    settings.CAMERA_SHM_NAME, CameraRingReader(settings.CAMERA_SHM_NAME, writable=False))
_processed = ProcessedFrameReader(settings.PROCESSED_SHM_NAME)

# Idle poll interval — keep CPU usage reasonable under many concurrent clients.
_POLL_S = 0.01


# How long a stream may go without a new frame before it writes anyway. The
# server only learns that a client left when it writes, and a stream that never
# writes keeps its thread and its slot (gateway/stream_slots.py) for good.
_IDLE_LIMIT_S = 5.0

#: The 503 message of a stream that ended before its first frame.
NO_FRAMES = "No video frames yet; retry shortly"


def _stream(next_part):
    """Yield the MJPEG parts of ``next_part(last_seq) -> (part or None, seq) | None``.

    Without a new frame for ``_IDLE_LIMIT_S`` the last part is sent again: the
    viewer keeps the picture it had and resumes by itself when frames return,
    while a client that left fails the write, which ends the stream. Before the
    first frame there is nothing to repeat, so the stream ends and the route
    answers 503 (``NO_FRAMES``), which viewers retry.
    """
    last = 0
    sent = None
    wrote = time.monotonic()
    while True:
        got = next_part(last)
        part = None
        if got is not None:
            part, last = got
        if part is None:
            if time.monotonic() - wrote < _IDLE_LIMIT_S:
                time.sleep(_POLL_S)
                continue
            if sent is None:
                return
            part = sent
        sent = part
        yield part
        # After the yield: a slow client's write is not idle time.
        wrote = time.monotonic()


def _generate(reader):
    """Yield an MJPEG multipart stream from a SHM frame *reader* (latest-wins)."""
    def next_part(last):
        got = reader.get_latest(last)
        return None if got is None else (format_mjpeg_frame(got[0]), got[1])

    return _stream(next_part)


def generate_raw():
    """MJPEG generator for /api/v1/video_feed (raw camera frames)."""
    return _generate(_camera)


def generate_processed():
    """MJPEG generator for /api/v1/video_feed_processed (detection overlay)."""
    return _generate(_processed)


# Training preview pacing: ~10 fps is plenty for framing captures and bounds
# the gateway-side decode/encode CPU cost (inference is stopped on this page,
# so the processed feed is frozen and unusable here).
_PREVIEW_INTERVAL_S = 0.1
_PREVIEW_WIDTH = 640

# Live stereo-config cache for the preview. The stereo alignment sliders write
# to the inference-service's camera config (ManagementControl.UpdateCamera);
# the preview must read the SAME values or slider changes would be invisible
# here (and captures would not match the aligned view). A short TTL keeps
# slider feedback snappy without a gRPC call per frame.
_STEREO_TTL_S = 1.0
_stereo_cache = {"at": 0.0, "value": None}


def get_live_stereo():
    """Return ``(enabled, alpha, offset, offset_y)`` from the live camera
    config, falling back to the env defaults when the inference-service is
    unreachable."""
    now = time.monotonic()
    if _stereo_cache["value"] is not None and now - _stereo_cache["at"] < _STEREO_TTL_S:
        return _stereo_cache["value"]
    value = (
        settings.STEREO_COMBINE == "blend",
        settings.STEREO_BLEND_ALPHA,
        settings.STEREO_OFFSET,
        settings.STEREO_OFFSET_Y,
    )
    try:
        import json

        from .grpc_clients import clients, inf

        cfg = json.loads(clients.management.GetCamera(inf.Empty(), timeout=2).json)
        value = (
            bool(cfg.get("current_stereo_enabled", value[0])),
            float(cfg.get("current_stereo_blend_alpha", value[1])),
            float(cfg.get("current_stereo_offset", value[2])),
            float(cfg.get("current_stereo_offset_y", value[3])),
        )
    except Exception as exc:  # noqa: BLE001 - preview must keep running
        logger.debug("live stereo config unavailable (%s); using defaults", exc)
    _stereo_cache["at"] = now
    _stereo_cache["value"] = value
    return value


def _preview_part(last):
    """The camera frame after ``last`` as a preview part (``None`` in its place
    when it cannot be decoded or encoded), or ``None`` without a new one."""
    got = _camera.get_latest_frame(last)
    if got is None:
        return None
    frame, seq = got
    if not isinstance(frame, np.ndarray):
        frame = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None, seq
    enabled, alpha, offset, offset_y = get_live_stereo()
    # A mosaic of IP cameras is never a side-by-side stereo pair.
    if enabled and _camera.ip_camera_count() == 0:
        frame = combine_stereo(
            frame, alpha=alpha, offset=offset, offset_y=offset_y
        )
    h, w = frame.shape[:2]
    if w > _PREVIEW_WIDTH:
        frame = cv2.resize(
            frame, (_PREVIEW_WIDTH, int(h * _PREVIEW_WIDTH / w)),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return (format_mjpeg_frame(buf.tobytes()) if ok else None), seq


def generate_training_preview():
    """MJPEG generator for /api/v1/training/preview.

    Takes the raw camera frame (decoding it only when the camera delivers
    JPEG), applies the same stereo combine the dataset capture (and the live
    detector) uses, downscales to the labeling width and encodes. CPU-only — no GPU involvement while the runtime is released.
    """
    due = 0.0

    def paced(last):
        nonlocal due
        now = time.monotonic()
        if now < due:
            time.sleep(due - now)
        started = time.monotonic()
        got = _preview_part(last)
        if got is not None:
            due = started + _PREVIEW_INTERVAL_S
        return got

    return _stream(paced)
