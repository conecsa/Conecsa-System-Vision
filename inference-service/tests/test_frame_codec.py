# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for the frame codec service (pure image ops)."""
import cv2
import numpy as np
import pytest
from api.services.frame_codec import (
    FrameCodecService,
    decode_frame_scaled,
    encode_frame,
)


def _jpeg_bytes(h=64, w=64):
    frame = np.full((h, w, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes(), frame


class TestEncodeDecode:
    def test_encode_returns_jpeg_magic(self):
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        data = encode_frame(frame)
        assert data is not None
        assert data[:2] == b"\xff\xd8"  # JPEG SOI marker

    def test_decode_scaled_full_res(self):
        jpg, frame = _jpeg_bytes(64, 64)
        decoded = decode_frame_scaled(jpg, scale=1)
        assert decoded is not None
        assert decoded.shape == frame.shape

    def test_decode_scaled_half_res(self):
        jpg, _ = _jpeg_bytes(64, 64)
        decoded = decode_frame_scaled(jpg, scale=2)
        assert decoded is not None
        assert decoded.shape[0] == 32 and decoded.shape[1] == 32

    def test_decode_unknown_scale_falls_back_to_half(self):
        jpg, _ = _jpeg_bytes(64, 64)
        decoded = decode_frame_scaled(jpg, scale=3)
        assert decoded is not None
        assert decoded.shape[0] == 32

    def test_decode_garbage_returns_none(self):
        assert decode_frame_scaled(b"not a jpeg", scale=1) is None


class TestApplyRgbLevels:
    def test_neutral_is_noop_identity(self):
        frame = np.full((4, 4, 3), 100, dtype=np.uint8)
        out = FrameCodecService.apply_rgb_levels(frame, 128, 128, 128)
        # Returns the same array unchanged.
        assert out is frame

    def test_none_frame_passthrough(self):
        assert FrameCodecService.apply_rgb_levels(None, 200, 128, 128) is None

    def test_doubling_red_channel(self):
        frame = np.full((2, 2, 3), 100, dtype=np.uint8)  # BGR all 100
        out = FrameCodecService.apply_rgb_levels(frame, 256, 128, 128)
        assert out is not None
        # R channel (index 2) scaled by 256/128 = 2 -> 200; others unchanged.
        assert np.all(out[:, :, 2] == 200)
        assert np.all(out[:, :, 1] == 100)
        assert np.all(out[:, :, 0] == 100)

    def test_clamps_to_255(self):
        frame = np.full((2, 2, 3), 200, dtype=np.uint8)
        out = FrameCodecService.apply_rgb_levels(frame, 255, 128, 128)
        assert out is not None
        assert out[:, :, 2].max() <= 255
        assert np.all(out[:, :, 2] == 255)


class TestCombineStereo:
    def test_disabled_returns_frame_unchanged(self, monkeypatch):
        monkeypatch.delenv("STEREO_COMBINE", raising=False)
        svc = FrameCodecService()
        frame = np.zeros((10, 20, 3), dtype=np.uint8)
        assert svc.combine_stereo(frame) is frame

    def test_none_frame(self, monkeypatch):
        monkeypatch.setenv("STEREO_COMBINE", "blend")
        svc = FrameCodecService()
        assert svc.combine_stereo(None) is None

    def test_enabled_halves_width(self, monkeypatch):
        monkeypatch.setenv("STEREO_COMBINE", "blend")
        svc = FrameCodecService()
        frame = np.zeros((10, 20, 3), dtype=np.uint8)
        out = svc.combine_stereo(frame)
        assert out is not None
        assert out.shape == (10, 10, 3)


class TestStereoConfig:
    def test_set_and_get_roundtrip(self, monkeypatch):
        monkeypatch.delenv("STEREO_COMBINE", raising=False)
        svc = FrameCodecService()
        svc.set_stereo_config(enabled=True, alpha=0.7, offset=0.2, offset_y=-0.1)
        cfg = svc.get_stereo_config()
        assert cfg["enabled"] is True
        assert cfg["alpha"] == pytest.approx(0.7)
        assert cfg["offset"] == pytest.approx(0.2)
        assert cfg["offset_y"] == pytest.approx(-0.1)

    def test_values_are_clamped(self):
        svc = FrameCodecService()
        svc.set_stereo_config(alpha=5.0, offset=9.0, offset_y=-9.0)
        cfg = svc.get_stereo_config()
        assert cfg["alpha"] == 1.0
        assert cfg["offset"] == 0.5
        assert cfg["offset_y"] == -0.5

    def test_partial_update_keeps_others(self):
        svc = FrameCodecService()
        svc.set_stereo_config(alpha=0.3)
        before = svc.get_stereo_config()["offset"]
        svc.set_stereo_config(offset=0.25)
        assert svc.get_stereo_config()["alpha"] == pytest.approx(0.3)
        assert svc.get_stereo_config()["offset"] == pytest.approx(0.25)
        assert before == 0.0


class TestRgbLevelTable:
    @staticmethod
    def _reference(frame, r, g, b):
        """The per-frame float computation the table replaced."""
        out = frame.astype(np.float32)
        out[:, :, 0] *= b / 128.0
        out[:, :, 1] *= g / 128.0
        out[:, :, 2] *= r / 128.0
        np.clip(out, 0, 255, out=out)
        return out.astype(np.uint8)

    @pytest.mark.parametrize("gains", [
        (0, 0, 0), (255, 255, 255), (165, 92, 137), (127, 128, 129), (1, 254, 128)])
    def test_every_level_matches_the_float_computation(self, gains):
        # All 256 levels in every channel, each channel in its own order.
        levels = np.arange(256, dtype=np.uint8)
        frame = np.stack([levels, levels[::-1], np.roll(levels, 77)], axis=-1).reshape(16, 16, 3)
        before = frame.copy()
        out = FrameCodecService.apply_rgb_levels(frame, *gains)
        assert out is not None and out.dtype == np.uint8
        assert np.array_equal(out, self._reference(frame, *gains))
        assert np.array_equal(frame, before), "the camera frame is shared: never modified"

    def test_every_gain_matches_the_float_computation(self):
        levels = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
        for gain in range(256):
            out = FrameCodecService.apply_rgb_levels(levels, gain, gain, gain)
            assert out is not None
            assert np.array_equal(out, self._reference(levels, gain, gain, gain)), gain


class TestStereoCombine:
    @staticmethod
    def _reference(frame, alpha, offset, offset_y):
        """The blend written out: right eye shifted over the left, black outside."""
        h, w = frame.shape[:2]
        half = w // 2
        left, right = frame[:, :half], frame[:, w - half:]
        sx, sy = round(offset * half), round(offset_y * h)
        shifted = np.zeros_like(right)
        for y in range(h):
            for x in range(half):
                if 0 <= y - sy < h and 0 <= x - sx < half:
                    shifted[y, x] = right[y - sy, x - sx]
        return cv2.addWeighted(left, alpha, shifted, 1.0 - alpha, 0.0)

    @pytest.mark.parametrize("width", [2, 3, 41, 64])
    @pytest.mark.parametrize("offset, offset_y", [
        (0.0, 0.0), (0.25, 0.0), (-0.25, 0.1), (0.5, -0.5), (-0.5, 0.5)])
    def test_pixels_match_the_written_out_blend(self, width, offset, offset_y):
        frame = np.random.default_rng(width).integers(0, 256, (12, width, 3), np.uint8)
        svc = FrameCodecService()
        svc.set_stereo_config(enabled=True, alpha=0.3, offset=offset, offset_y=offset_y)
        out = svc.combine_stereo(frame)
        assert out is not None
        assert np.array_equal(out, self._reference(frame, 0.3, offset, offset_y))
