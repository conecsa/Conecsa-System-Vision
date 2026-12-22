# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for the gateway EventService bus."""
from gateway.events import EventService


class TestPublishSnapshot:
    def test_publish_increments_version(self):
        svc = EventService()
        assert svc.publish("a")["version"] == 1
        assert svc.publish("b")["version"] == 2

    def test_snapshot_keys(self):
        svc = EventService()
        _v, snap = svc.snapshot()
        assert snap["type"] == "state_snapshot"
        assert "models" in snap["keys"]
        # A fresh subscriber must re-read the application type too.
        assert "application" in snap["keys"]

    def test_stats_snapshot(self):
        svc = EventService()
        svc.publish_stats({"fps": 12})
        version, stats = svc.stats_snapshot()
        assert version == 1
        assert stats == {"fps": 12}


class TestWaitForChanges:
    def test_new_events_since_version(self):
        svc = EventService()
        svc.publish("a")
        svc.publish("b")
        version, events, _sv, _stats, changed = svc.wait_for_changes(1, None, 0.1)
        assert changed is True
        assert version == 2
        assert [e["type"] for e in events] == ["b"]

    def test_timeout(self):
        svc = EventService()
        _v, events, _sv, stats, changed = svc.wait_for_changes(0, None, 0.05)
        assert changed is False
        assert events == []
        assert stats is None

    def test_stats_channel_wakes_waiter(self):
        svc = EventService()
        svc.publish_stats({"fps": 30})
        _v, _events, stats_version, stats, changed = svc.wait_for_changes(0, 0, 0.1)
        assert changed is True
        assert stats == {"fps": 30}
        assert stats_version == 1

    def test_stats_opt_out(self):
        svc = EventService()
        svc.publish_stats({"fps": 30})
        _v, _events, stats_version, stats, changed = svc.wait_for_changes(0, None, 0.05)
        assert changed is False
        assert stats_version is None


class TestSlowSubscriber:
    """A subscriber behind the replay buffer must reconcile, not skip events."""

    @staticmethod
    def _bus(published, capacity=2):
        svc = EventService(history_limit=capacity)
        for n in range(published):
            svc.publish(f"e{n + 1}")
        return svc

    def test_an_evicted_event_becomes_a_snapshot(self):
        version, events, *_ = self._bus(3).wait_for_changes(0, None, 0.1)
        assert version == 3
        assert [(e["type"], e["version"]) for e in events] == [("state_snapshot", 3)]

    def test_the_oldest_kept_event_is_still_replayed(self):
        _v, events, *_ = self._bus(3).wait_for_changes(1, None, 0.1)
        assert [e["type"] for e in events] == ["e2", "e3"]

    def test_a_cursor_ahead_of_the_bus_reconciles(self):
        version, events, *_ = self._bus(1).wait_for_changes(9, None, 0.1)
        assert version == 1
        assert [e["type"] for e in events] == ["state_snapshot"]

    def test_stats_are_delivered_beside_the_snapshot_and_alone(self):
        svc = self._bus(3)
        svc.publish_stats({"fps": 30})
        version, events, stats_version, stats, _ = svc.wait_for_changes(0, 0, 0.1)
        assert [e["type"] for e in events] == ["state_snapshot"] and stats == {"fps": 30}
        svc.publish_stats({"fps": 31})
        _v, events, _sv, stats, _ = svc.wait_for_changes(version, stats_version, 0.1)
        assert events == [] and stats == {"fps": 31}
