# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Change ledger: no object is missed, and none is counted twice."""
from collections import Counter

import numpy as np
from api.config import Config
from api.models import Detection, DetectionResult
from api.services.change_ledger import ChangeLedger, breakdown
from api.services.detection_service import DetectionService

CAP = Counter({("cap", None): 1})
NONE: Counter = Counter()


class _Feed:
    """Frames at 30 fps into a ledger with the default hold."""

    def __init__(self, **kwargs):
        self.now = 100.0
        self.seq = 0
        self.ledger = ChangeLedger(clock=lambda: self.now, **kwargs)

    def show(self, counts, frames=1, model="m"):
        for _ in range(frames):
            self.now += 1 / 30
            self.seq += 1
            seq = self.seq
            self.ledger.observe(counts, model, lambda seq=seq: {"result_seq": seq}, f"f{seq}")

    def filed(self, after=0):
        return [e["snapshot"]["result_seq"] for e in self.ledger.results(after)]


def test_an_object_seen_in_one_frame_is_filed_with_that_frame():
    feed = _Feed()
    feed.show(NONE, 5)
    feed.show(CAP)
    feed.show(NONE, 5)
    assert feed.filed()[0] == 6
    assert feed.ledger.results(0)[0]["processed"] == "f6"


def test_two_equal_objects_in_a_row_are_two_changes():
    feed = _Feed()
    for _ in range(2):
        feed.show(CAP, 2)
        feed.show(NONE, 5)
    appeared = [e for e in feed.ledger.results(0) if e["processed"]]
    assert len(appeared) == 2


def test_an_object_lost_for_a_frame_or_two_is_still_the_same():
    feed = _Feed()
    for _ in range(10):
        feed.show(CAP, 3)
        feed.show(NONE, 2)
    assert feed.ledger.latest_id() == 1


def test_a_static_scene_files_one_change():
    feed = _Feed()
    feed.show(CAP, 300)
    assert feed.ledger.latest_id() == 1


def test_another_class_is_filed_at_once_even_during_a_gap():
    feed = _Feed()
    feed.show(CAP)
    feed.show(NONE)
    feed.show(Counter({("bottle", None): 1}))
    assert feed.filed() == [1, 3]


def test_a_new_model_files_what_it_sees_but_not_an_empty_picture():
    feed = _Feed()
    feed.show(CAP)
    feed.show(CAP, model="other")
    assert feed.filed() == [1, 2]
    empty = _Feed()
    empty.show(NONE)
    empty.show(NONE, model="other")
    assert empty.ledger.latest_id() == 0


def test_the_ledger_is_bounded_and_keeps_few_frames():
    feed = _Feed(capacity=6, frame_capacity=2, hold_s=0.0)
    for _ in range(10):
        feed.show(CAP)
        feed.show(NONE)
    entries = feed.ledger.results(0)
    assert [e["change_id"] for e in entries] == list(range(15, 21))
    assert sum(e["processed"] is not None for e in entries) == 2
    assert feed.ledger.results(19)[0]["change_id"] == 20


def test_the_breakdown_counts_per_class_and_area():
    assert breakdown([
        {"class_name": "cap", "area": None}, {"class_name": "cap", "area": None},
        {"class_name": "cap", "area": {"label": "zone"}},
    ]) == Counter({("cap", None): 2, ("cap", "zone"): 1})


def _result(seq, *names):
    return DetectionResult(
        detections=[Detection(0, n, 0.9, bbox=(0, 0, 10, 10), center=(5, 5), color="#ff0000")
                    for n in names],
        processed_image=np.zeros((36, 64, 3), np.uint8), inference_time=0.0,
        num_detections=len(names), raw_image=None, seq=seq)


def test_the_snapshot_reports_an_object_that_is_already_gone():
    svc = DetectionService(Config())
    for result in (_result(1), _result(2, "cap"), _result(3)):
        svc.last_detection_result = result
        svc.observe_change(result)

    snap = svc.detections_snapshot(include_frame=True, after_change_id=0)
    assert snap["total"] == 0 and snap["latest_change_id"] == 1
    [item] = snap["change_results"]
    assert item["change_id"] == 1 and item["result_seq"] == 2
    assert item["detections"][0]["class_name"] == "cap"
    assert isinstance(item["frame"], str)

    assert svc.detections_snapshot(after_change_id=1)["change_results"] == []
    plain = svc.detections_snapshot(include_frame=False)
    assert plain["change_epoch"] == svc.changes.epoch and "change_results" not in plain
