# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for the processed-frame seqlock ring (conecsa_shm.processed_ring, v2)."""
import hashlib
import os
import struct
import threading
import uuid

import pytest
from conecsa_shm import processed_ring
from conecsa_shm.processed_ring import (
    _OFF_WRITE_SEQ,
    ProcessedFrameReader,
    ProcessedFrameWriter,
)


@pytest.fixture
def ring():
    name = f"conecsa-test-proc-{uuid.uuid4().hex[:8]}"
    writer = ProcessedFrameWriter(shm_name=name, slot_bytes=4096)
    reader = ProcessedFrameReader(shm_name=name)
    yield writer, reader
    reader.close()
    writer.close()
    os.unlink(f"/dev/shm/{name}")


class _TornStruct:
    """struct proxy firing a hook right before the validation seq read."""

    def __init__(self, hook):
        self._hook = hook
        self._seq_reads = 0

    def unpack_from(self, fmt, buf, offset=0):
        if offset == _OFF_WRITE_SEQ:
            self._seq_reads += 1
            if self._seq_reads == 2:
                self._hook()
        return struct.unpack_from(fmt, buf, offset)

    def __getattr__(self, name):
        return getattr(struct, name)

    def pack_into(self, *args, **kwargs):
        return struct.pack_into(*args, **kwargs)


class TestProcessedRing:
    def test_round_trip(self, ring):
        writer, reader = ring
        writer.publish(b"\xff\xd8jpeg-bytes")
        got = reader.get_latest(0)
        assert got is not None
        jpg, seq = got
        assert jpg == b"\xff\xd8jpeg-bytes"
        assert seq % 2 == 0
        assert reader.get_latest(seq) is None

    def test_an_open_publication_window_is_never_read(self, ring):
        writer, reader = ring
        writer.publish(b"stable")
        # Manually open a window (odd seq) as a crashed/mid-write producer.
        struct.pack_into("<Q", writer._mm, _OFF_WRITE_SEQ, writer._seq + 1)
        assert reader.get_latest(0) is None
        struct.pack_into("<Q", writer._mm, _OFF_WRITE_SEQ, writer._seq)
        assert reader.get_latest(0) is not None

    def test_a_torn_copy_is_retried_never_mixed(self, ring, monkeypatch):
        writer, reader = ring
        writer.publish(b"A" * 32)
        monkeypatch.setattr(
            processed_ring, "struct",
            _TornStruct(lambda: writer.publish(b"B" * 32)))
        got = reader.get_latest(0)
        assert got is not None
        jpg, _ = got
        assert jpg == b"B" * 32, "a torn read must retry, not mix frames"

    def test_checksummed_stress_run_yields_no_corrupt_frame(self, ring):
        writer, reader = ring
        stop = threading.Event()

        def make_frame(n):
            return (hashlib.sha256(str(n).encode()).digest() * 2)[:48]

        def produce():
            n = 0
            while not stop.is_set():
                writer.publish(make_frame(n))
                n += 1

        producer = threading.Thread(target=produce, daemon=True)
        producer.start()
        try:
            accepted = 0
            last = 0
            while accepted < 500:
                got = reader.get_latest(last)
                if got is None:
                    continue
                jpg, seq = got
                last = seq
                n = seq // 2 - 1
                assert jpg == make_frame(n), f"corrupt frame at seq {seq}"
                accepted += 1
        finally:
            stop.set()
            producer.join(5)


def test_the_default_slot_fits_a_busy_ip_camera_mosaic(monkeypatch):
    # A 2x2 mosaic at the default cell size is 2560x1440; a frame larger than
    # a slot is dropped and freezes the processed feed.
    monkeypatch.delenv("PROCESSED_SHM_SLOT_BYTES", raising=False)
    from conecsa_shm.processed_ring import _default_slot_bytes

    assert _default_slot_bytes() == 4 << 20


class TestOpenRetries:
    """The gateway retries every 10 ms per viewer: a failed open must cost nothing."""

    @pytest.fixture
    def path(self):
        path = f"/dev/shm/conecsa-test-proc-{uuid.uuid4().hex[:8]}"
        yield path
        if os.path.exists(path):
            os.unlink(path)

    @pytest.mark.parametrize("size", [0, 16, 4096])
    def test_a_segment_still_being_created_leaks_no_descriptor(self, path, size, caplog):
        with open(path, "wb") as f:
            f.write(b"\0" * size)
        reader = ProcessedFrameReader(shm_name=os.path.basename(path))
        before = len(os.listdir("/proc/self/fd"))
        for _ in range(20):
            assert reader.get_latest(0) is None
        assert len(os.listdir("/proc/self/fd")) <= before
        assert not caplog.records, "not a fault: nothing to log at 100 Hz"
        os.unlink(path)
        writer = ProcessedFrameWriter(shm_name=os.path.basename(path), slot_bytes=4096)
        writer.publish(b"jpeg")
        got = reader.get_latest(0)
        assert got is not None and got[0] == b"jpeg"
        reader.close()
        writer.close()

    def test_a_failing_mapping_leaks_no_descriptor(self, path, monkeypatch):
        with open(path, "wb") as f:
            f.write(b"\0" * 4096)
        reader = ProcessedFrameReader(shm_name=os.path.basename(path))

        def fail(*_a, **_k):
            raise OSError("cannot map")

        monkeypatch.setattr(processed_ring.mmap, "mmap", fail)
        before = len(os.listdir("/proc/self/fd"))
        for _ in range(20):
            assert reader.get_latest(0) is None
        assert len(os.listdir("/proc/self/fd")) <= before


class TestProducerRestart:
    """A viewer keeps its cursor across a producer restart and must go on
    getting frames at once, not after the old run's frame count."""

    def _viewers(self, reader, frame):
        """Two viewers at different points of the first run."""
        first = reader.get_latest(0)
        assert first is not None and first[0] == frame
        return [first[1], first[1] - 6]

    @pytest.mark.parametrize("slot_bytes", [4096, 8192, 2048])
    def test_every_viewer_gets_the_first_new_frame(self, ring, slot_bytes):
        writer, reader = ring
        for n in range(10):
            writer.publish(b"old-%d" % n)
        cursors = self._viewers(reader, b"old-9")
        restarted = ProcessedFrameWriter(shm_name=writer._name, slot_bytes=slot_bytes)
        # The last frame of the previous run is not replayed as a new one.
        assert all(reader.get_latest(c) is None for c in cursors)
        for n in range(12):  # equal counters included
            restarted.publish(b"new-%d" % n)
            for i, cursor in enumerate(cursors):
                got = reader.get_latest(cursor)
                assert got is not None and got[0] == b"new-%d" % n
                assert got[1] > cursor
                cursors[i] = got[1]
        restarted.close()

    def test_restarts_in_a_row_keep_the_cursor_increasing(self, ring):
        writer, reader = ring
        cursor = 0
        for run, slot_bytes in enumerate([4096, 8192, 8192, 4096, 4096]):
            producer = ProcessedFrameWriter(shm_name=writer._name, slot_bytes=slot_bytes)
            for n in range(3):
                producer.publish(b"%d-%d" % (run, n))
                got = reader.get_latest(cursor)
                assert got is not None and got[0] == b"%d-%d" % (run, n) and got[1] > cursor
                cursor = got[1]
            producer.close()

    def test_a_segment_that_goes_away_and_comes_back(self, ring):
        writer, reader = ring
        writer.publish(b"old")
        got = reader.get_latest(0)
        assert got is not None
        os.unlink(f"/dev/shm/{writer._name}")
        assert reader.get_latest(got[1]) is None and not reader.is_available()
        restarted = ProcessedFrameWriter(shm_name=writer._name, slot_bytes=4096)
        restarted.publish(b"new")
        again = reader.get_latest(got[1])
        assert again is not None and again[0] == b"new"
        restarted.close()

    def test_a_crash_inside_a_publication_is_closed(self, ring):
        writer, reader = ring
        writer.publish(b"old")
        struct.pack_into("<Q", writer._mm, _OFF_WRITE_SEQ, writer._seq + 1)
        restarted = ProcessedFrameWriter(shm_name=writer._name, slot_bytes=4096)
        restarted.publish(b"new")
        got = reader.get_latest(2)
        assert got is not None and got[0] == b"new" and got[1] % 2 == 0
        restarted.close()
