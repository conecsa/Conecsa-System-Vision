# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Conformance tests for the shared bounded SQLite queue.

Both subclasses (the gateway's AuditBuffer, the inference-service's
DetectionBufferService) inherit this machinery; a minimal subclass here pins
the shared contract: ring eviction, drain/ack, corruption quarantine, and the
cooldown-retry degraded mode.
"""
import os
import sqlite3

import pytest
from conecsa_common import BoundedSqliteQueue


class MiniQueue(BoundedSqliteQueue):
    TABLE = "items"
    LOG_NAME = "mini queue"
    SELECT_COLUMNS = ("id", "body", "size_bytes")
    DISABLE_COOLDOWN_S = 60.0

    def _create_schema(self, conn):
        conn.execute(
            "CREATE TABLE IF NOT EXISTS items ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " body TEXT NOT NULL,"
            " size_bytes INTEGER NOT NULL)"
        )

    def _row_to_record(self, row):
        return {"id": row[0], "body": row[1]}

    def push(self, body: str):
        if self._disabled:
            return
        size = len(body.encode("utf-8"))
        with self._lock:
            if self._disabled:
                return
            try:
                self._db().execute(
                    "INSERT INTO items (body, size_bytes) VALUES (?, ?)",
                    (body, size))
                self._db().commit()
                self._count += 1
                self._bytes += size
                self._evict_over_caps()
            except sqlite3.Error:
                self._handle_db_error("push")


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


def make_queue(tmp_path, clock, max_records=100, max_bytes=1 << 20):
    return MiniQueue(str(tmp_path / "q.db"), max_records, max_bytes,
                     clock=clock)


class TestRingContract:
    def test_round_trip_and_persistence(self, tmp_path, clock):
        q = make_queue(tmp_path, clock)
        q.push("one")
        q.push("two")
        assert q.pending_count() == 2
        q._close()
        again = make_queue(tmp_path, clock)
        assert again.pending_count() == 2
        page = again.list_backlog()
        assert [r["body"] for r in page["records"]] == ["one", "two"]

    def test_record_cap_evicts_oldest(self, tmp_path, clock):
        q = make_queue(tmp_path, clock, max_records=3)
        for i in range(6):
            q.push(f"item-{i}")
        bodies = [r["body"] for r in q.list_backlog()["records"]]
        assert bodies == ["item-3", "item-4", "item-5"]

    def test_byte_cap_evicts_oldest_but_keeps_the_newest(self, tmp_path, clock):
        q = make_queue(tmp_path, clock, max_bytes=10)
        q.push("aaaaaaaa")   # 8 bytes
        q.push("bbbbbbbb")   # over: evicts the oldest
        bodies = [r["body"] for r in q.list_backlog()["records"]]
        assert bodies == ["bbbbbbbb"]

    def test_ack_is_idempotent_and_batched(self, tmp_path, clock):
        q = make_queue(tmp_path, clock, max_records=1000)
        for i in range(700):  # crosses the 500-id chunking
            q.push(f"i{i}")
        ids = []
        while True:
            page = q.list_backlog(limit=200)
            if not page["records"]:
                break
            page_ids = [r["id"] for r in page["records"]]
            ids.extend(page_ids)
            q.ack(page_ids)
        assert len(set(ids)) == 700
        assert q.pending_count() == 0
        assert q.ack(ids) == 0


class TestRecovery:
    def test_corruption_is_quarantined_never_deleted(self, tmp_path, clock):
        path = tmp_path / "q.db"
        path.write_bytes(b"this is not a sqlite database at all")
        q = make_queue(tmp_path, clock)
        q.push("fresh")
        assert q.pending_count() == 1
        quarantined = [f for f in os.listdir(tmp_path)
                       if f.startswith("q.db.corrupt-")]
        assert quarantined, "the corrupt trail must survive for diagnosis"
        assert (tmp_path / quarantined[0]).read_bytes().startswith(b"this is")

    def test_a_failed_reopen_cools_down_then_recovers(self, tmp_path, clock,
                                                      monkeypatch):
        q = make_queue(tmp_path, clock)
        q.push("before")

        # Break both the live connection and the reopen path.
        def explode(*_args, **_kwargs):
            raise sqlite3.OperationalError("disk I/O error")

        real_open = q._open
        monkeypatch.setattr(q, "_open", explode)
        assert q._conn is not None
        q._conn.close()
        q._conn = None
        q.push("lost")
        assert q._disabled is True
        assert q.pending_count() == 0
        assert q.health()["enabled"] is False
        assert q.health()["degraded_reason"]

        # Still degraded within the cooldown, even after the fault clears.
        monkeypatch.setattr(q, "_open", real_open)
        clock.now += 30
        assert q._disabled is True

        # Past the cooldown the next operation reopens and the queue works.
        clock.now += 31
        q.push("after")
        assert q.health()["enabled"] is True
        bodies = [r["body"] for r in q.list_backlog()["records"]]
        assert "after" in bodies
        assert "before" in bodies, "the pre-fault data was never deleted"


class StampedQueue(MiniQueue):
    """A queue that stamps its rows the way the real buffers do."""

    SELECT_COLUMNS = ("id", "body", "size_bytes", "captured_at")

    def _create_schema(self, conn):
        conn.execute(
            "CREATE TABLE IF NOT EXISTS items ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " body TEXT NOT NULL,"
            " captured_at REAL,"
            " size_bytes INTEGER NOT NULL)"
        )

    def _row_to_record(self, row):
        return {"id": row[0], "body": row[1], "captured_at": row[3]}

    def push(self, body: str):
        boot, mono = self._capture_stamp()
        with self._lock:
            self._db().execute(
                "INSERT INTO items (body, size_bytes, captured_at, boot_id, captured_mono)"
                " VALUES (?, 1, ?, ?, ?)", (body, self._wall(), boot, mono))
            self._db().commit()
            self._count += 1


class Device:
    """A device's three clock readings, scripted: boot id, monotonic, wall."""

    def __init__(self, boot="boot-1", mono=50.0, wall=1_000.0):
        self.boot, self.mono, self.wall = boot, mono, wall

    def attach(self, queue):
        queue._boot_id = lambda: self.boot
        queue._mono = lambda: self.mono
        queue._wall = lambda: self.wall
        return queue

    def run(self, seconds):
        self.mono += seconds
        self.wall += seconds

    def reboot(self, wall):
        """A new kernel: a new boot id, monotonic from zero, clock at the floor."""
        self.boot, self.mono, self.wall = self.boot + "+", 5.0, wall


def stamped(tmp_path, clock, device):
    return device.attach(StampedQueue(str(tmp_path / "q.db"), 100, 1 << 20, clock=clock))


def ages(queue):
    return [(r["body"], round(r["age_s"], 3), r["clock"])
            for r in queue.list_backlog()["records"]]


class TestRecordAge:
    """A record's age survives the hub stepping the device's wall clock."""

    def test_a_forward_step_after_capture_does_not_age_the_record(self, tmp_path, clock):
        device = Device(wall=1_000.0)  # booted at the floor, never synced
        queue = stamped(tmp_path, clock, device)
        queue.push("before the first sync")
        device.run(90.0)
        device.wall = 1_800_000_000.0  # the hub relays the time: decades forward
        assert ages(queue) == [("before the first sync", 90.0, "monotonic")]
        page = queue.list_backlog()
        assert page["device_now"] - page["records"][0]["captured_at"] > 1e9, \
            "the wall-clock difference is the bug this replaces"

    def test_a_backward_step_does_not_move_the_record_to_drain_time(self, tmp_path, clock):
        device = Device(wall=1_900_000_000.0)
        queue = stamped(tmp_path, clock, device)
        queue.push("old")
        device.run(600.0)
        device.wall = 1_800_000_000.0  # stepped back by years
        assert ages(queue) == [("old", 600.0, "monotonic")]

    def test_a_record_of_an_earlier_boot_is_dated_from_that_boot_s_anchor(self, tmp_path, clock):
        device = Device(wall=1_800_000_000.0)
        queue = stamped(tmp_path, clock, device)
        queue.note_clock_sync()  # the hub was in contact in this boot
        device.run(100.0)
        queue.push("then the hub went away")
        device.run(50.0)
        # Power cut; 1000 s later the device boots at its floor, then the hub
        # returns and steps the clock to the true time.
        true_now = device.wall + 1_000.0
        device.reboot(wall=device.wall - 300.0)
        queue = stamped(tmp_path, clock, device)
        device.wall = true_now
        assert ages(queue) == [("then the hub went away", 1_050.0, "anchor")]

    def test_a_boot_that_never_met_the_hub_leaves_only_the_wall_clock(self, tmp_path, clock):
        device = Device(wall=1_800_000_000.0)
        queue = stamped(tmp_path, clock, device)
        queue.push("no anchor")
        device.reboot(wall=device.wall + 40.0)
        queue = stamped(tmp_path, clock, device)
        assert ages(queue) == [("no anchor", 40.0, "wall")]

    def test_rows_written_before_the_columns_existed_are_wall_dated(self, tmp_path, clock):
        legacy = MiniQueue(str(tmp_path / "q.db"), 100, 1 << 20, clock=clock)
        legacy.push("legacy")
        with sqlite3.connect(str(tmp_path / "q.db")) as raw:  # the pre-upgrade shape
            raw.execute("ALTER TABLE items DROP COLUMN boot_id")
            raw.execute("ALTER TABLE items DROP COLUMN captured_mono")
            raw.execute("DROP TABLE clock_anchors")
        upgraded = MiniQueue(str(tmp_path / "q.db"), 100, 1 << 20, clock=clock)
        [record] = upgraded.list_backlog()["records"]
        assert record["body"] == "legacy" and record["clock"] == "wall"

    def test_anchors_are_rate_limited_and_pruned_with_their_rows(self, tmp_path, clock):
        device = Device()
        queue = stamped(tmp_path, clock, device)
        queue.note_clock_sync()
        device.run(1.0)
        queue.note_clock_sync()  # too soon: the first anchor stands
        anchors = queue._db().execute("SELECT boot_id, mono FROM clock_anchors").fetchall()
        assert anchors == [("boot-1", 50.0)]
        queue.push("kept")
        device.reboot(wall=device.wall)
        queue = stamped(tmp_path, clock, device)
        queue.note_clock_sync()
        boots = {row[0] for row in queue._db().execute("SELECT boot_id FROM clock_anchors")}
        assert boots == {"boot-1", "boot-1+"}, "a boot with rows left keeps its anchor"
        queue.ack([r["id"] for r in queue.list_backlog()["records"]])
        device.run(queue.ANCHOR_INTERVAL_S)
        queue.note_clock_sync()
        boots = {row[0] for row in queue._db().execute("SELECT boot_id FROM clock_anchors")}
        assert boots == {"boot-1+"}
