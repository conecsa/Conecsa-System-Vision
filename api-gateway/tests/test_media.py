# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for MJPEG frame framing, idle streams and the training preview."""
import socket
import threading
import time

import cv2
import numpy as np
import pytest
from flask import Flask
from gateway import media, stream_slots
from gateway.controllers import api_bp
from gateway.media import format_mjpeg_frame
from gateway.stream_slots import StreamSlots
from gateway.training import training_bp
from waitress.server import create_server


class TestFormatMjpegFrame:
    def test_wraps_with_multipart_boundary(self):
        out = format_mjpeg_frame(b"JPEGDATA")
        assert out == (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            b"JPEGDATA\r\n"
        )

    def test_starts_with_boundary(self):
        assert format_mjpeg_frame(b"x").startswith(b"--frame\r\n")

    def test_ends_with_crlf(self):
        assert format_mjpeg_frame(b"x").endswith(b"\r\n")

    def test_preserves_payload_bytes(self):
        payload = bytes(range(256))
        out = format_mjpeg_frame(payload)
        assert payload in out

    def test_empty_payload(self):
        out = format_mjpeg_frame(b"")
        assert out == b"--frame\r\nContent-Type: image/jpeg\r\n\r\n\r\n"


class _Camera:
    """One frame, in the form the camera delivers it."""

    def __init__(self, frame, ip_cameras=0):
        self._frame = frame
        self._ip_cameras = ip_cameras

    def get_latest_frame(self, last_seq):
        return (self._frame, 1) if last_seq < 1 else None

    def ip_camera_count(self):
        return self._ip_cameras


class TestTrainingPreview:
    @pytest.fixture
    def codec(self, monkeypatch):
        """Counts of the JPEG work done, by operation."""
        calls = {"imencode": 0, "imdecode": 0}
        for name in calls:
            real = getattr(cv2, name)

            def counted(*args, _name=name, _real=real):
                calls[_name] += 1
                return _real(*args)

            monkeypatch.setattr(media.cv2, name, counted)
        return calls

    @staticmethod
    def _preview(monkeypatch, camera, stereo=False):
        monkeypatch.setattr(media, "_camera", camera)
        monkeypatch.setattr(media, "get_live_stereo", lambda: (stereo, 0.5, 0.0, 0.0))
        part = next(media.generate_training_preview())
        jpg = part.split(b"\r\n\r\n", 1)[1]
        image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        return image.shape[:2]

    def test_a_raw_frame_is_encoded_once_and_never_decoded(self, monkeypatch, codec):
        frame = np.zeros((720, 1280, 3), np.uint8)
        monkeypatch.setattr(media, "_camera", _Camera(frame))
        monkeypatch.setattr(media, "get_live_stereo", lambda: (False, 0.5, 0.0, 0.0))
        next(media.generate_training_preview())
        assert codec == {"imencode": 1, "imdecode": 0}

    def test_a_jpeg_frame_is_decoded_once(self, monkeypatch, codec):
        ok, buf = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))
        assert ok
        codec["imencode"] = 0
        monkeypatch.setattr(media, "_camera", _Camera(buf.tobytes()))
        monkeypatch.setattr(media, "get_live_stereo", lambda: (False, 0.5, 0.0, 0.0))
        next(media.generate_training_preview())
        assert codec == {"imencode": 1, "imdecode": 1}

    def test_stereo_combines_a_pair_but_never_a_mosaic(self, monkeypatch):
        frame = np.zeros((360, 1280, 3), np.uint8)
        assert self._preview(monkeypatch, _Camera(frame), stereo=True) == (360, 640)
        assert self._preview(monkeypatch, _Camera(frame, ip_cameras=2), stereo=True) == (180, 640)


class _Source:
    """Both reader interfaces over a frame the test may or may not publish."""

    def __init__(self):
        self.seq = 0

    def get_latest(self, last_seq):
        return (b"JPEG%d" % self.seq, self.seq) if self.seq > last_seq else None

    def get_latest_frame(self, last_seq):
        return (np.zeros((36, 64, 3), np.uint8), self.seq) if self.seq > last_seq else None

    def ip_camera_count(self):
        return 0


@pytest.fixture
def source(monkeypatch):
    source = _Source()
    monkeypatch.setattr(media, "_camera", source)
    monkeypatch.setattr(media, "_processed", source)
    monkeypatch.setattr(media, "get_live_stereo", lambda: (False, 0.5, 0.0, 0.0))
    monkeypatch.setattr(media, "_IDLE_LIMIT_S", 0.2)
    return source


GENERATORS = ["generate_raw", "generate_processed", "generate_training_preview"]


class TestIdleStreams:
    @pytest.mark.parametrize("generator", GENERATORS)
    def test_it_ends_when_no_frame_ever_comes(self, source, generator):
        assert list(getattr(media, generator)()) == []

    @pytest.mark.parametrize("generator", GENERATORS)
    def test_the_last_frame_is_repeated_until_a_new_one_comes(self, source, generator):
        source.seq = 1
        stream = getattr(media, generator)()
        first = next(stream)
        started = time.monotonic()
        assert next(stream) == next(stream) == first
        assert time.monotonic() - started >= 0.4, "only once per idle limit"
        source.seq = 2
        started = time.monotonic()
        next(stream)
        assert time.monotonic() - started < 0.2, "a new frame is sent at once"

    def test_undecodable_frames_do_not_keep_a_stream_open(self, source, monkeypatch):
        seqs = iter(range(1, 10_000))
        monkeypatch.setattr(source, "get_latest_frame", lambda _last: (b"broken", next(seqs)))
        assert list(media.generate_training_preview()) == []


class TestDisconnectedViewers:
    """A real waitress server with one stream slot: a viewer that leaves while
    no frames come gives the slot back without the producer returning."""

    @pytest.fixture
    def server(self, source, monkeypatch):
        slots = StreamSlots(1)
        monkeypatch.setattr(stream_slots, "slots", slots)
        app = Flask(__name__)
        app.register_blueprint(api_bp)
        app.register_blueprint(training_bp)
        listener = socket.create_server(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = create_server(app, sockets=[listener], threads=2)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        yield port, slots
        server.task_dispatcher.shutdown(timeout=2)
        server.close()

    @staticmethod
    def _open(port, path):
        client = socket.create_connection(("127.0.0.1", port), timeout=5)
        client.sendall(f"GET {path} HTTP/1.1\r\nHost: device\r\n\r\n".encode())
        return client

    @staticmethod
    def _wait_open(slots, count):
        deadline = time.monotonic() + 5
        while slots.open != count and time.monotonic() < deadline:
            time.sleep(0.01)
        return slots.open == count

    def test_without_any_frame_the_answer_is_a_503_the_viewer_retries(self, server):
        # A browser fires "error" on an <img> for this, not for an empty stream.
        port, slots = server
        client = self._open(port, "/api/v1/video_feed_processed")
        head = client.recv(4096)
        assert head.startswith(b"HTTP/1.1 503") and b"Retry-After" in head
        assert self._wait_open(slots, 0)
        client.close()

    @pytest.mark.parametrize("frames", [0, 1], ids=["before-the-first-frame", "after-a-frame"])
    @pytest.mark.parametrize("path", [
        "/api/v1/video_feed", "/api/v1/video_feed_processed", "/api/v1/training/preview"])
    def test_the_slot_is_free_again(self, server, source, path, frames):
        port, slots = server
        source.seq = frames
        client = self._open(port, path)
        if frames:
            assert client.recv(64).startswith(b"HTTP/1.1 200")
        assert self._wait_open(slots, 1)
        client.close()
        assert self._wait_open(slots, 0), "the slot is still held"

        source.seq += 1
        again = self._open(port, path)
        assert again.recv(64).startswith(b"HTTP/1.1 200")
        again.close()
