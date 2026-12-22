# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Trigger → result correlation: the ledger, the pipeline hand-offs and the
snapshot's ``trigger_results``."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from api.config import Config
from api.models.detection_models import Detection, DetectionResult
from api.services.detection_service import DetectionService
from api.services.gpio_service import GPIOService
from api.services.processing_pipeline import ProcessingPipelineService
from api.services.trigger_ledger import STATUS_EXPIRED, STATUS_OK, TriggerLedger
from test_pipeline_quiesce import (
    FakeCodec,
    FakeConsumer,
    FakeDetection,
    FakeGpio,
    FakeOverlay,
    FakeRing,
    FakeStats,
    FakeVideo,
    _wait_until,
)


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _ids(entries):
    return [(e["trigger_id"], e["status"]) for e in entries]


class TestLedger:
    def test_a_frame_admitted_after_the_trigger_answers_it(self):
        ledger = TriggerLedger()
        first = ledger.open("trigger")
        carried = ledger.admit(ledger.mark())
        assert carried == (first,)
        assert ledger.results(0) == []  # still in the pipeline
        ledger.complete(carried, {"total": 3})
        [entry] = ledger.results(0)
        assert (entry["trigger_id"], entry["source"], entry["status"]) == (1, "trigger", STATUS_OK)
        assert entry["snapshot"] == {"total": 3}

    def test_a_frame_marked_before_the_trigger_never_answers_it(self):
        ledger = TriggerLedger()
        mark = ledger.mark()  # the frame passed the gate…
        ledger.open("gpio")  # …then the trigger fired
        assert ledger.admit(mark) == ()
        assert ledger.admit(ledger.mark()) == (1,)

    def test_two_triggers_before_a_frame_get_one_entry_each(self):
        ledger = TriggerLedger()
        ledger.open("gpio")
        ledger.open("gpio")
        carried = ledger.admit(ledger.mark())
        ledger.complete(carried, {"total": 0})
        assert _ids(ledger.results(0)) == [(1, STATUS_OK), (2, STATUS_OK)]
        assert _ids(ledger.results(1)) == [(2, STATUS_OK)]
        assert ledger.results(2) == []

    def test_a_dropped_frame_hands_its_triggers_to_the_next_one(self):
        ledger = TriggerLedger()
        ledger.open("trigger")
        carried = ledger.admit(ledger.mark())
        assert ledger.admit(ledger.mark()) == ()  # one frame owns it at a time
        ledger.release(carried)
        assert ledger.admit(ledger.mark()) == carried

    def test_an_unanswered_trigger_expires(self):
        clock = _Clock()
        ledger = TriggerLedger(timeout_s=5.0, clock=clock)
        ledger.open("gpio")
        clock.now += 4.9
        assert ledger.results(0) == []
        clock.now += 0.2
        assert _ids(ledger.results(0)) == [(1, STATUS_EXPIRED)]
        assert ledger.admit(ledger.mark()) == ()
        # A late completion does not rewrite the outcome.
        ledger.complete((1,), {"total": 1})
        assert _ids(ledger.results(0)) == [(1, STATUS_EXPIRED)]

    @pytest.mark.parametrize("reader_first", [False, True])
    def test_a_frame_finishing_past_the_deadline_does_not_answer(self, reader_first):
        # Same outcome whether or not a reader swept the ledger in between.
        clock = _Clock()
        ledger = TriggerLedger(timeout_s=5.0, clock=clock)
        first = ledger.open("api")
        admitted = ledger.admit(ledger.mark())
        clock.now += 5.1
        if reader_first:
            ledger.results(0)
        ledger.complete(admitted, {"seq": 1})
        entry, = ledger.results(0)
        assert (entry["trigger_id"], entry["status"], entry["snapshot"]) == (first, "expired", None)

    def test_a_frame_finishing_just_inside_the_deadline_answers(self):
        clock = _Clock()
        ledger = TriggerLedger(timeout_s=5.0, clock=clock)
        ledger.open("api")
        admitted = ledger.admit(ledger.mark())
        clock.now += 4.9
        ledger.complete(admitted, {"seq": 1})
        clock.now += 1.0
        assert [e["status"] for e in ledger.results(0)] == ["ok"]

    def test_results_never_skip_past_an_unresolved_trigger(self):
        ledger = TriggerLedger()
        ledger.open("trigger")
        slow = ledger.admit(ledger.mark())
        ledger.open("trigger")
        fast = ledger.admit(ledger.mark())
        ledger.complete(fast, {"n": 2})
        assert ledger.results(0) == []  # 1 is still in flight
        ledger.complete(slow, {"n": 1})
        assert [e["snapshot"]["n"] for e in ledger.results(0)] == [1, 2]

    def test_the_window_is_bounded_and_only_the_newest_keep_frames(self):
        ledger = TriggerLedger(capacity=4, frame_capacity=2)
        for _ in range(6):
            ledger.open("trigger")
            ledger.complete(ledger.admit(ledger.mark()), {}, processed=object(), raw=object())
        entries = ledger.results(0)
        assert [e["trigger_id"] for e in entries] == [3, 4, 5, 6]
        assert [e["processed"] is not None for e in entries] == [False, False, True, True]
        assert ledger.latest_id() == 6

    def test_waiting_triggers_are_bounded(self):
        ledger = TriggerLedger(capacity=2)
        for _ in range(3):
            ledger.open("gpio")
        assert _ids(ledger.results(0)) == [(1, STATUS_EXPIRED)]


class _LedgerDetection(FakeDetection):
    """FakeDetection with a ledger; ``enabled`` plays the detection trigger."""

    def __init__(self):
        super().__init__()
        self.triggers = TriggerLedger()
        self.resolved = []
        self.release.set()

    def finish(self, outputs, frame, metas, inference_time=0.0, generation=None, cameras=None):
        result = super().finish(outputs, frame, metas, inference_time, generation)
        result.seq = self.finished
        return result

    def resolve_triggers(self, ids, result):
        self.resolved.append((tuple(ids), result.seq))
        self.triggers.complete(ids, {"result_seq": result.seq})


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setenv("TENSORRT_CONTEXTS", "1")
    import conecsa_shm.processed_ring as ring_mod
    ring = FakeRing()
    monkeypatch.setattr(ring_mod, "ProcessedFrameWriter", lambda: ring)
    consumer, detection = FakeConsumer(), _LedgerDetection()
    pipeline = ProcessingPipelineService(
        consumer, FakeCodec(), detection, FakeStats(), FakeGpio(), FakeOverlay(), FakeVideo())
    yield SimpleNamespace(pipeline=pipeline, consumer=consumer, detection=detection, ring=ring)
    detection.release.set()
    pipeline.close()


class TestPipelineCorrelation:
    def test_the_frame_in_flight_when_the_trigger_fires_does_not_answer_it(self, rig):
        det = rig.detection
        det.release.clear()
        rig.consumer.push(1)
        assert det.infer_started.wait(3.0)  # frame 1 was admitted before the trigger
        trigger = det.triggers.open("trigger")
        det.release.set()
        assert _wait_until(lambda: det.finished == 1)
        assert det.resolved == []
        rig.consumer.push(2)
        assert _wait_until(lambda: det.resolved == [((trigger,), 2)])
        assert rig.pipeline.inflight == 0

    def test_every_finished_frame_reaches_the_change_ledger(self, rig):
        # After the frame's triggers: a reader that sees the change must also
        # find the trigger it answered.
        det = rig.detection
        seen = []
        det.observe_change = lambda result: seen.append((result.seq, len(det.resolved)))
        det.triggers.open("trigger")
        for seq in (1, 2):
            rig.consumer.push(seq)
            assert _wait_until(lambda n=seq: len(seen) == n)
        assert seen == [(1, 1), (2, 1)]

    def test_a_stale_frame_hands_the_trigger_to_the_next_frame(self, rig):
        det = rig.detection
        det.release.clear()
        trigger = det.triggers.open("gpio")
        rig.consumer.push(1)
        assert det.infer_started.wait(3.0)
        det.generation += 1  # the runtime changed under frame 1 → dropped
        det.release.set()
        assert _wait_until(lambda: rig.pipeline.stale_drops == 1)
        assert det.resolved == []
        rig.consumer.push(2)
        assert _wait_until(lambda: bool(det.resolved))
        assert det.resolved[0][0] == (trigger,)

    def test_a_pulse_shorter_than_the_inference_is_answered(self, rig, monkeypatch):
        # Regression: the closed gate repeated the last picture in the turns
        # after the frame still in inference, which was then dropped as late.
        det = rig.detection
        rig.consumer.push(1)
        assert _wait_until(lambda: len(rig.ring.published) == 1)

        det.release.clear()
        det.infer_started.clear()
        trigger = det.triggers.open("gpio")
        rig.consumer.push(2)
        assert det.infer_started.wait(3.0)
        monkeypatch.setattr(rig.pipeline._gpio, "should_process_frame", lambda: False)
        rig.consumer.push(3)
        assert _wait_until(lambda: len(rig.ring.published) == 2)

        det.release.set()
        assert _wait_until(lambda: det.resolved == [((trigger,), 2)])
        assert _wait_until(lambda: rig.pipeline._frozen_seq == 2)
        # Its picture missed its turn and is what the closed gate repeats next.
        assert len(rig.ring.published) == 2
        assert rig.pipeline.inflight == 0

    def test_a_frame_older_than_the_newest_picture_is_still_dropped(self, rig):
        det = rig.detection
        det.release.clear()
        trigger = det.triggers.open("gpio")
        rig.consumer.push(1)
        assert det.infer_started.wait(3.0)
        rig.pipeline._publish(b"newer", 5)  # a faster lane finished first
        det.release.set()
        assert _wait_until(lambda: rig.pipeline.inflight == 0)
        assert det.finished == 0 and det.resolved == []
        rig.consumer.push(6)
        assert _wait_until(lambda: det.resolved == [((trigger,), 1)])

    def test_frames_without_a_trigger_resolve_nothing(self, rig):
        rig.consumer.push(1)
        rig.consumer.push(2)
        assert _wait_until(lambda: rig.detection.finished == 2)
        assert rig.detection.resolved == []


class TestGpioEdge:
    def test_a_rising_edge_opens_a_trigger_and_names_it_in_the_event(self):
        published = []
        events = SimpleNamespace(
            publish=lambda event_type, keys=None, source="api", data=None:
            published.append(data))
        ledger = TriggerLedger()
        shm = SimpleNamespace(available=True, enabled=True, trigger=False)
        service = GPIOService.__new__(GPIOService)
        vars(service).update(_shm=shm, _last_attach=0.0, _events=events, _gate_open=True,
                             _gate_lock=threading.Lock(), _ledger=ledger)
        service.should_process_frame()
        shm.trigger = True
        assert service.should_process_frame() is True
        assert service.should_process_frame() is True
        assert published == [{"active": False}, {"active": True, "trigger_id": 1}]
        # The frame that saw the edge takes its mark afterwards: it answers.
        assert ledger.admit(ledger.mark()) == (1,)


def _result(seq, name):
    return DetectionResult(
        detections=[Detection(0, name, 0.9, bbox=(0, 0, 10, 10), center=(5, 5),
                              color="#ff0000")],
        processed_image=np.zeros((36, 64, 3), np.uint8), inference_time=0.0,
        num_detections=1, raw_image=np.zeros((36, 64, 3), np.uint8), seq=seq)


class TestSnapshotTriggerResults:
    def test_the_trigger_result_is_its_own_frame_not_the_latest(self):
        svc = DetectionService(Config())
        first = svc.enable_trigger()
        svc.resolve_triggers(svc.triggers.admit(svc.triggers.mark()), _result(7, "cap"))
        svc.last_detection_result = _result(9, "bottle")  # the stream moved on

        snap = svc.detections_snapshot(include_frame=True, after_trigger_id=0)
        assert snap["result_seq"] == 9 and snap["latest_trigger_id"] == first
        [item] = snap["trigger_results"]
        assert item["trigger_id"] == first and item["trigger_status"] == "ok"
        assert item["trigger_source"] == "trigger"
        assert item["result_seq"] == 7
        assert item["detections"][0]["class_name"] == "cap"
        assert isinstance(item["frame"], str) and item["raw_frame"] is None

        assert svc.detections_snapshot(after_trigger_id=first)["trigger_results"] == []

    def test_without_a_cursor_only_the_ledger_position_is_reported(self):
        svc = DetectionService(Config())
        snap = svc.detections_snapshot(include_frame=False)
        assert snap["latest_trigger_id"] == 0 and snap["result_seq"] == 0
        assert snap["trigger_epoch"] == svc.triggers.epoch
        assert "trigger_results" not in snap

    def test_an_expired_trigger_is_reported_without_a_result(self):
        svc = DetectionService(Config())
        clock = _Clock()
        svc.triggers = TriggerLedger(timeout_s=1.0, clock=clock)
        svc.enable_trigger()
        clock.now += 2.0
        [item] = svc.detections_snapshot(after_trigger_id=0)["trigger_results"]
        assert item == {"trigger_id": 1, "trigger_source": "trigger",
                        "trigger_status": STATUS_EXPIRED}
