# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""The camera reader hands frames on in the form the camera delivers them."""
import cv2
import numpy as np
import pytest
from api.services import consumer_service
from api.services.consumer_service import ConsumerService


class _Ring:
    """Stands in for the main camera ring; serves one frame."""

    attach_generation = 1
    frame = None

    def __init__(self, *_args, **_kwargs):
        pass

    def is_available(self):
        return True

    def read_health_bytes(self):
        return b""

    def get_latest_frame(self, last_seq):
        return (self.frame, 2) if last_seq < 2 else None


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setattr(consumer_service, "CameraRingReader", _Ring)
    encodes = []
    monkeypatch.setattr(cv2, "imencode", lambda *a: encodes.append(a) or (False, None))

    def run(frame):
        monkeypatch.setattr(_Ring, "frame", frame)
        return ConsumerService("unused").wait_for_frame(0, timeout=3.0), encodes

    return run


def test_a_raw_frame_is_passed_on_without_an_encode(capture):
    frame = np.zeros((4, 4, 3), np.uint8)
    got, encodes = capture(frame)
    assert got.npy is frame and got.jpg is None and got.seq == 1
    assert encodes == []


def test_a_jpeg_frame_is_passed_on_as_it_came(capture):
    got, encodes = capture(b"\xff\xd8jpeg")
    assert got.jpg == b"\xff\xd8jpeg" and got.npy is None
    assert encodes == []
