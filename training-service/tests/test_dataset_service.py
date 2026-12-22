# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for DatasetService validation and on-disk CRUD."""
import json
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from service import dataset_service
from service.dataset_service import (
    LEGACY_GEOMETRY,
    Box,
    DatasetError,
    DatasetService,
    ImageEntry,
    NamedBox,
    NamedPolygon,
    Polygon,
    geometry_for,
    normalize_geometry,
    validate_dataset_name,
)

_DATASET_ID = "0123abcd-4567-89ab-cdef-000000000000"


@pytest.fixture
def ds(tmp_path):
    return DatasetService(_DATASET_ID, str(tmp_path), config=None)


def _write_classes(tmp_path, classes):
    (tmp_path / "classes.json").write_text(json.dumps(classes))


class TestValidateDatasetName:
    def test_valid_name_is_stripped(self):
        assert validate_dataset_name("  My Dataset-1 ") == "My Dataset-1"

    def test_empty_rejected(self):
        with pytest.raises(DatasetError):
            validate_dataset_name("   ")
        with pytest.raises(DatasetError):
            # Callers are gRPC handlers, so a missing field can reach this as None:
            # assert it is rejected, not that the type checker forbids it.
            validate_dataset_name(None)  # pyright: ignore[reportArgumentType]

    def test_too_long_rejected(self):
        with pytest.raises(DatasetError):
            validate_dataset_name("x" * 65)

    def test_invalid_characters_rejected(self):
        for bad in ("has/slash", "dollar$", "semi;colon"):
            with pytest.raises(DatasetError):
                validate_dataset_name(bad)


class TestClassColorSuffix:
    """Class names may carry a "name #rrggbb" color; dataset names may not."""

    def test_add_class_accepts_a_hex_suffix(self, ds):
        assert ds.add_class("cap #ff0000") == ["cap #ff0000"]

    def test_class_names_still_reject_path_tricks(self, ds):
        for bad in ("has/slash", "dollar$", "semi;colon"):
            with pytest.raises(DatasetError):
                ds.add_class(bad)

    def test_dataset_names_still_reject_hash(self):
        with pytest.raises(DatasetError):
            validate_dataset_name("my #dataset")

    def test_data_yaml_keeps_the_color_suffix(self, tmp_path):
        # The '#' must survive as data, not be swallowed as a YAML comment —
        # build_split emits names as single-quoted scalars.
        cfg = SimpleNamespace(runs_dir=str(tmp_path / "runs"))
        svc = DatasetService(_DATASET_ID, str(tmp_path), config=cfg)
        svc.add_class("cap #ff0000")
        svc.add_class("bottle")
        for n in range(2):
            entry = svc.add_image(b"img%d" % n)
            svc.set_labels(entry.image_id, [Box(0, 0.5, 0.5, 0.2, 0.2)])

        result = svc.build_split("job-1")
        assert result.geometry == "frames"
        with open(result.yaml_path) as f:
            data = yaml.safe_load(f)

        assert data["nc"] == 2
        assert data["names"] == ["cap #ff0000", "bottle"]

    def test_build_split_with_auto_tile_writes_the_crops_of_both_splits(self, tmp_path):
        # The default TRAIN_TILE=auto slices every 16:9 frame into the K=2
        # grid the inference-service runs, for the validation split too, so
        # the metrics describe the deployed geometry. This is the split a
        # federated shard goes through as well.
        cv2 = pytest.importorskip("cv2")
        np = pytest.importorskip("numpy")
        cfg = SimpleNamespace(runs_dir=str(tmp_path / "runs"))
        svc = DatasetService(_DATASET_ID, str(tmp_path), config=cfg)
        svc.add_class("cap")
        ok, jpeg = cv2.imencode(".jpg", np.full((720, 1280, 3), 90, dtype=np.uint8))
        assert ok
        ids = []
        for n in range(3):
            entry = svc.add_image(jpeg.tobytes() + b"%d" % n)  # three photos
            # Wholly inside tile 0 (x 192..448 px); tile 1 becomes background.
            svc.set_labels(entry.image_id, [Box(0, 0.25, 0.5, 0.2, 0.2)])
            ids.append(entry.image_id)

        result = svc.build_split("job-1", tile="auto")

        assert result.geometry == "tiles:auto"
        assert result.stats.tiles == 6 and result.stats.whole == 0
        assert (result.train_count, result.valid_count) == (4, 2)
        root = tmp_path / "runs" / "job-1" / "dataset"
        for split in ("train", "valid"):
            crops = sorted(p.name for p in (root / split / "images").iterdir())
            assert crops, split
            assert all(name.endswith(("_t0.jpg", "_t1.jpg")) for name in crops), crops
            for name in crops:
                assert (root / split / "labels" / name.replace(".jpg", ".txt")).exists()
        written = {p.name for s in ("train", "valid") for p in (root / s / "images").iterdir()}
        assert written == {f"{i}_t{k}.jpg" for i in ids for k in (0, 1)}


class TestDataclasses:
    def test_box_fields(self):
        b = Box(1, 0.5, 0.5, 0.2, 0.3)
        assert (b.class_id, b.cx, b.cy, b.w, b.h) == (1, 0.5, 0.5, 0.2, 0.3)

    def test_image_entry_default_replica_false(self):
        e = ImageEntry("id", 1.0, labeled=True, box_count=2)
        assert e.replica is False


class TestCheckId:
    def test_valid_uuid_like_id(self):
        DatasetService._check_id(_DATASET_ID)  # no raise

    def test_rejects_bad_id(self):
        for bad in ("", "UPPER", "has space", "path/traversal"):
            with pytest.raises(DatasetError):
                DatasetService._check_id(bad)


class TestImageCrud:
    def test_add_then_get_roundtrip(self, ds):
        entry = ds.add_image(b"jpeg-bytes")
        assert isinstance(entry, ImageEntry)
        assert entry.labeled is False
        assert ds.get_image_bytes(entry.image_id) == b"jpeg-bytes"

    def test_list_images(self, ds):
        ds.add_image(b"a")
        ds.add_image(b"b")
        assert len(ds.list_images()) == 2

    def test_get_missing_image_raises(self, ds):
        with pytest.raises(DatasetError):
            ds.get_image_bytes("11111111-1111-1111-1111-111111111111")

    def test_delete_image(self, ds):
        entry = ds.add_image(b"a")
        ds.delete_image(entry.image_id)
        assert ds.list_images() == []

    def test_frozen_dataset_rejects_add(self, ds):
        ds.frozen = True
        with pytest.raises(DatasetError):
            ds.add_image(b"a")


class TestLabels:
    def test_set_and_get_labels_roundtrip(self, ds, tmp_path):
        _write_classes(tmp_path, ["cap", "bottle"])
        entry = ds.add_image(b"img")
        boxes = [Box(0, 0.5, 0.5, 0.2, 0.2), Box(1, 0.1, 0.1, 0.05, 0.05)]
        ds.set_labels(entry.image_id, boxes)
        got = ds.get_labels(entry.image_id)
        assert len(got) == 2
        assert got[0].class_id == 0
        assert got[1].class_id == 1

    def test_unlabeled_image_returns_empty(self, ds):
        entry = ds.add_image(b"img")
        assert ds.get_labels(entry.image_id) == []

    def test_set_labels_rejects_unknown_class(self, ds, tmp_path):
        _write_classes(tmp_path, ["cap"])
        entry = ds.add_image(b"img")
        with pytest.raises(DatasetError):
            ds.set_labels(entry.image_id, [Box(5, 0.5, 0.5, 0.2, 0.2)])

    def test_set_labels_rejects_out_of_range_coords(self, ds, tmp_path):
        _write_classes(tmp_path, ["cap"])
        entry = ds.add_image(b"img")
        with pytest.raises(DatasetError):
            ds.set_labels(entry.image_id, [Box(0, 1.5, 0.5, 0.2, 0.2)])

    def test_empty_labels_removes_file(self, ds, tmp_path):
        _write_classes(tmp_path, ["cap"])
        entry = ds.add_image(b"img")
        ds.set_labels(entry.image_id, [Box(0, 0.5, 0.5, 0.2, 0.2)])
        ds.set_labels(entry.image_id, [])
        assert ds.get_labels(entry.image_id) == []


class TestAddLabeledImage:
    def test_writes_image_and_labels(self, ds):
        entry = ds.add_labeled_image(b"img", [NamedBox("cap", 0.5, 0.5, 0.2, 0.2)])
        assert entry.labeled is True
        assert entry.box_count == 1
        assert ds.get_image_bytes(entry.image_id) == b"img"
        got = ds.get_labels(entry.image_id)
        assert len(got) == 1
        assert (got[0].cx, got[0].cy) == (0.5, 0.5)

    def test_missing_class_is_appended(self, ds):
        # No classes.json yet — the class list starts from this upload.
        ds.add_labeled_image(b"img", [NamedBox("cap", 0.5, 0.5, 0.2, 0.2)])
        assert ds.get_classes() == ["cap"]

    def test_existing_class_reused_by_index(self, ds, tmp_path):
        _write_classes(tmp_path, ["cap", "bottle"])
        entry = ds.add_labeled_image(b"img", [NamedBox("bottle", 0.5, 0.5, 0.2, 0.2)])
        assert ds.get_classes() == ["cap", "bottle"]
        assert ds.get_labels(entry.image_id)[0].class_id == 1

    def test_mixed_known_and_new_classes(self, ds, tmp_path):
        _write_classes(tmp_path, ["cap"])
        entry = ds.add_labeled_image(b"img", [
            NamedBox("box", 0.2, 0.2, 0.1, 0.1),
            NamedBox("cap", 0.5, 0.5, 0.2, 0.2),
            NamedBox("box", 0.8, 0.8, 0.1, 0.1),
        ])
        assert ds.get_classes() == ["cap", "box"]
        ids = [b.class_id for b in ds.get_labels(entry.image_id)]
        assert ids == [1, 0, 1]

    def test_invalid_class_name_fails_before_any_write(self, ds, tmp_path):
        _write_classes(tmp_path, ["cap"])
        with pytest.raises(DatasetError):
            ds.add_labeled_image(b"img", [
                NamedBox("cap", 0.5, 0.5, 0.2, 0.2),
                NamedBox("bad/name", 0.5, 0.5, 0.2, 0.2),
            ])
        assert ds.list_images() == []
        assert ds.get_classes() == ["cap"]

    def test_out_of_range_coords_fail_before_any_write(self, ds):
        with pytest.raises(DatasetError):
            ds.add_labeled_image(b"img", [NamedBox("cap", 1.5, 0.5, 0.2, 0.2)])
        assert ds.list_images() == []
        assert ds.get_classes() == []

    def test_frozen_dataset_rejects(self, ds):
        ds.frozen = True
        with pytest.raises(DatasetError):
            ds.add_labeled_image(b"img", [NamedBox("cap", 0.5, 0.5, 0.2, 0.2)])

    def test_empty_boxes_creates_unlabeled_entry(self, ds):
        entry = ds.add_labeled_image(b"img", [])
        assert entry.labeled is False
        assert entry.box_count == 0
        assert ds.get_labels(entry.image_id) == []


class TestMetaCorruptionIsReported:
    def test_corrupt_meta_is_quarantined_not_silently_empty(self, tmp_path,
                                                            caplog):
        import logging as _logging

        from service.config import Config
        from service.dataset_service import DatasetService

        root = tmp_path / "ds"
        ds = DatasetService("11111111-1111-1111-1111-111111111111",
                            str(root), Config())
        ds.write_meta("D1")
        meta_file = root / "meta.json"
        meta_file.write_text('{"trunc')

        with caplog.at_level(_logging.ERROR):
            ds.meta()
        assert (root / "meta.json.corrupt").exists(), "evidence must survive"
        assert any("corrupt" in r.message for r in caplog.records)


class TestGeometryHelpers:
    def test_geometry_for_size(self):
        assert geometry_for(640) == {"letterbox": 640}
        assert geometry_for(1280) == {"letterbox": 1280}
        assert geometry_for(0) == {"native": True}
        assert geometry_for(-1) == {"native": True}

    def test_normalize_unknown_values_fall_back_to_legacy(self):
        for bad in (None, {}, [], "native", {"letterbox": "x"}, {"letterbox": 0},
                    {"native": False}):
            assert normalize_geometry(bad) == LEGACY_GEOMETRY
        assert normalize_geometry({"native": True, "letterbox": 640}) == {"native": True}
        assert normalize_geometry({"letterbox": "1280"}) == {"letterbox": 1280}


class TestDatasetGeometry:
    def _ds(self, tmp_path, name="ds"):
        return DatasetService(_DATASET_ID, str(tmp_path / name),
                              config=SimpleNamespace(MIN_IMAGES=20))

    def test_write_meta_records_the_given_geometry(self, tmp_path):
        ds = self._ds(tmp_path)
        ds.write_meta("Native", geometry={"native": True})
        meta = json.loads((tmp_path / "ds" / "meta.json").read_text())
        assert meta["geometry"] == {"native": True}
        assert ds.geometry() == {"native": True}
        assert ds.info()["geometry"] == {"native": True}

    def test_write_meta_without_geometry_records_legacy_letterbox(self, tmp_path):
        ds = self._ds(tmp_path)
        ds.write_meta("Default")
        meta = json.loads((tmp_path / "ds" / "meta.json").read_text())
        assert meta["geometry"] == {"letterbox": 640}

    def test_geometry_is_fixed_at_creation(self, tmp_path):
        ds = self._ds(tmp_path)
        ds.write_meta("D", geometry={"letterbox": 640})
        ds.write_meta("D renamed", geometry={"native": True})
        assert ds.geometry() == {"letterbox": 640}

    def test_legacy_meta_without_key_reads_as_letterbox_640(self, tmp_path):
        root = tmp_path / "ds"
        root.mkdir()
        (root / "meta.json").write_text(
            json.dumps({"name": "Old", "created_at": 1.0, "cover_image_id": ""}))
        ds = self._ds(tmp_path)
        assert ds.geometry() == {"letterbox": 640}
        ds.check_geometry(640)  # must not raise
        with pytest.raises(DatasetError, match="640×640 letterboxed"):
            ds.check_geometry(0)

    def test_legacy_meta_is_backfilled_on_the_next_save(self, tmp_path):
        root = tmp_path / "ds"
        root.mkdir()
        (root / "meta.json").write_text(
            json.dumps({"name": "Old", "created_at": 1.0, "cover_image_id": ""}))
        ds = self._ds(tmp_path)
        ds.rename("Still old")
        meta = json.loads((root / "meta.json").read_text())
        assert meta["geometry"] == {"letterbox": 640}
        assert meta["name"] == "Still old"

    def test_check_geometry_accepts_a_match(self, tmp_path):
        ds = self._ds(tmp_path)
        ds.write_meta("Native", geometry={"native": True})
        ds.check_geometry(0)
        ds.write_meta("Boxed", geometry={"letterbox": 640})  # different dataset
        self._ds(tmp_path, "other").write_meta("Boxed", geometry={"letterbox": 640})
        self._ds(tmp_path, "other").check_geometry(640)

    def test_check_geometry_rejects_letterbox_dataset_in_native_mode(self, tmp_path):
        ds = self._ds(tmp_path)
        ds.write_meta("Shop floor", geometry={"letterbox": 640})
        with pytest.raises(DatasetError) as exc:
            ds.check_geometry(0)
        msg = str(exc.value)
        assert "Shop floor" in msg
        assert "640×640 letterboxed images" in msg
        assert "TRAIN_DATASET_IMG_SIZE=640" in msg
        assert "create a new dataset" in msg

    def test_check_geometry_rejects_native_dataset_in_letterbox_mode(self, tmp_path):
        ds = self._ds(tmp_path)
        ds.write_meta("Hi-res", geometry={"native": True})
        with pytest.raises(DatasetError) as exc:
            ds.check_geometry(640)
        msg = str(exc.value)
        assert "native-resolution images" in msg
        assert "TRAIN_DATASET_IMG_SIZE=0" in msg

    def test_check_geometry_rejects_a_different_square(self, tmp_path):
        ds = self._ds(tmp_path)
        ds.write_meta("D", geometry={"letterbox": 640})
        with pytest.raises(DatasetError, match="TRAIN_DATASET_IMG_SIZE=640"):
            ds.check_geometry(1280)


class TestBuildSplitTiles:
    """``build_split`` with the default tile geometry (real JPEGs; cv2 needed)."""

    def _service(self, tmp_path):
        cfg = SimpleNamespace(runs_dir=str(tmp_path / "runs"))
        svc = DatasetService(_DATASET_ID, str(tmp_path), config=cfg)
        svc.add_class("logo")
        return svc

    def _add(self, svc, width, height, boxes):
        cv2 = pytest.importorskip("cv2")
        np = pytest.importorskip("numpy")
        ok, buf = cv2.imencode(".jpg", np.full((height, width, 3), 90, dtype=np.uint8))
        assert ok
        # Trailing bytes differ: a different photo every call.
        entry = svc.add_image(buf.tobytes() + b"%08d" % len(svc.list_images()))
        svc.set_labels(entry.image_id, boxes)
        return entry.image_id

    def test_native_frames_become_tile_crops_and_square_ones_stay_whole(self, tmp_path):
        pytest.importorskip("cv2")
        svc = self._service(tmp_path)
        wide = [self._add(svc, 1280, 720, [Box(0, 0.5, 0.5, 0.1, 0.1)]) for _ in range(2)]
        square = self._add(svc, 640, 640, [Box(0, 0.5, 0.5, 0.1, 0.1)])

        result = svc.build_split("job-t", tile="auto")

        assert result.geometry == "tiles:auto"
        assert result.stats.tiles == 4 and result.stats.whole == 1
        assert result.train_count + result.valid_count == 5
        root = tmp_path / "runs" / "job-t" / "dataset"
        files = sorted(p.name for split in ("train", "valid")
                       for p in (root / split / "images").iterdir())
        assert files == sorted([f"{i}_t{k}.jpg" for i in wide for k in (0, 1)]
                               + [f"{square}.jpg"])
        assert (root / "train" / "images" / f"{square}.jpg").is_symlink() or \
            (root / "valid" / "images" / f"{square}.jpg").is_symlink()
        # A crop's label is renormalised to the 720 px tile: 128 px wide box → 128/720.
        crop_label = next(p for split in ("train", "valid")
                          for p in (root / split / "labels").iterdir()
                          if p.name == f"{wide[0]}_t0.txt")
        w = float(crop_label.read_text().split()[3])
        assert w == pytest.approx(128 / 720, abs=1e-3)

    def test_tile_off_keeps_the_symlink_layout(self, tmp_path):
        pytest.importorskip("cv2")
        svc = self._service(tmp_path)
        self._add(svc, 1280, 720, [Box(0, 0.5, 0.5, 0.1, 0.1)])
        self._add(svc, 1280, 720, [Box(0, 0.5, 0.5, 0.1, 0.1)])
        result = svc.build_split("job-w")
        assert result.geometry == "frames" and result.stats.tiles == 0
        root = tmp_path / "runs" / "job-w" / "dataset"
        assert all(p.is_symlink() for split in ("train", "valid")
                   for p in (root / split / "images").iterdir())

    def test_all_images_kept_whole_reports_frames(self, tmp_path):
        pytest.importorskip("cv2")
        svc = self._service(tmp_path)
        self._add(svc, 640, 640, [Box(0, 0.5, 0.5, 0.1, 0.1)])
        self._add(svc, 640, 640, [Box(0, 0.5, 0.5, 0.1, 0.1)])
        result = svc.build_split("job-l", tile="auto")
        assert result.geometry == "frames" and result.stats.whole == 2

    @pytest.mark.parametrize("flagged", [True, False])
    def test_a_photo_and_its_copies_stay_on_one_side(self, tmp_path, flagged):
        svc = self._service(tmp_path)
        for _ in range(5):
            image_id = self._add(svc, 640, 640, [Box(0, 0.5, 0.5, 0.1, 0.1)])
            svc.replicate_image(image_id, 3)
        if not flagged:  # as after an export and re-import
            meta = svc._load_meta()
            meta["replica_image_ids"] = []
            svc._save_meta(meta)
        result = svc.build_split("job-r")
        root = tmp_path / "runs" / "job-r" / "dataset"
        train, valid = ([p.read_bytes() for p in (root / side / "images").iterdir()]
                        for side in ("train", "valid"))
        assert not set(train) & set(valid)
        # One validation photo, once; the other four train with their copies.
        assert (len(train), len(valid)) == (16, 1) == (result.train_count, result.valid_count)


class TestRemoveClassIsAtomic:
    """Label ids and the class list change together, or not at all."""

    _ROW = "0.500000 0.500000 0.200000 0.200000\n"

    @pytest.fixture
    def abc(self, ds, tmp_path):
        """[A, B, C] with one image labeled per class; returns {name: image id}."""
        _write_classes(tmp_path, ["A", "B", "C"])
        ids = {}
        for class_id, name in enumerate("ABC"):
            ids[name] = ds.add_image(b"img").image_id
            ds.set_labels(ids[name], [Box(class_id, 0.5, 0.5, 0.2, 0.2)])
        return ids

    @staticmethod
    def _names(svc, ids):
        """{image's original class: the class names its labels now read as}."""
        classes = svc.get_classes()
        return {name: [classes[b.class_id] for b in svc.get_labels(image_id)]
                for name, image_id in ids.items()}

    def _reopen(self, tmp_path):
        return DatasetService(_DATASET_ID, str(tmp_path), config=None)

    def test_labels_keep_their_class_names(self, ds, abc, tmp_path):
        assert ds.remove_class(1) == ["A", "C"]
        want = {"A": ["A"], "B": [], "C": ["C"]}
        assert self._names(ds, abc) == want
        assert self._names(self._reopen(tmp_path), abc) == want
        assert not list(tmp_path.glob(".class-change*"))

    def test_a_failure_while_staging_changes_nothing(self, ds, abc, tmp_path, monkeypatch):
        def fail(*_a, **_k):
            raise OSError("disk full")

        monkeypatch.setattr(dataset_service, "atomic_write_json", fail)
        with pytest.raises(OSError):
            ds.remove_class(1)
        want = {"A": ["A"], "B": ["B"], "C": ["C"]}
        assert self._names(ds, abc) == want
        assert self._names(self._reopen(tmp_path), abc) == want
        assert not list(tmp_path.glob(".class-change*"))

    @pytest.mark.parametrize("step", range(4))
    def test_an_interruption_after_the_commit_is_finished_later(
            self, ds, abc, tmp_path, monkeypatch, step):
        # Renames after the commit: old labels out, new labels in, class list
        # in, change directory retired.
        calls = {"n": -1}  # the commit itself is not one of them
        real_rename, real_replace = os.rename, os.replace

        def flaky(real):
            def call(src, dst):
                if ".class-change" in str(src) + str(dst) and ".tmp-" not in str(src):
                    if calls["n"] == step:
                        raise OSError("I/O error")
                    calls["n"] += 1
                return real(src, dst)
            return call

        with monkeypatch.context() as m:
            m.setattr(dataset_service.os, "rename", flaky(real_rename))
            m.setattr(dataset_service.os, "replace", flaky(real_replace))
            with pytest.raises(OSError):
                ds.remove_class(1)
            # Still failing: labels are refused rather than read under wrong names.
            with pytest.raises(OSError):
                ds.get_labels(abc["C"])

        want = {"A": ["A"], "B": [], "C": ["C"]}
        assert self._names(self._reopen(tmp_path), abc) == want
        assert not list(tmp_path.glob(".class-change*"))

    def test_the_same_handle_recovers_too(self, ds, abc, monkeypatch):
        with monkeypatch.context() as m:
            m.setattr(ds, "_finish_class_change", lambda: None)
            ds.remove_class(1)
        assert self._names(ds, abc) == {"A": ["A"], "B": [], "C": ["C"]}


class TestReplicateRollback:
    """A failed replication leaves the dataset as it was."""

    @staticmethod
    def _files(tmp_path):
        return {str(p.relative_to(tmp_path)): p.read_bytes()
                for p in tmp_path.rglob("*") if p.is_file()}

    @pytest.fixture
    def image_id(self, ds, tmp_path):
        _write_classes(tmp_path, ["A"])
        image_id = ds.add_image(b"img").image_id
        ds.set_labels(image_id, [Box(0, 0.5, 0.5, 0.2, 0.2)])
        ds.replicate_image(image_id, 1)
        return image_id

    @pytest.mark.parametrize("writer", ["_write_shapes", "_save_meta"])
    def test_a_failed_write_is_rolled_back(self, ds, image_id, tmp_path, monkeypatch, writer):
        before = self._files(tmp_path)

        def fail(*_a, **_k):
            raise OSError("disk full")

        monkeypatch.setattr(ds, writer, fail)
        with pytest.raises(OSError):
            ds.replicate_image(image_id, 3)
        assert self._files(tmp_path) == before

    def test_a_half_written_jpeg_is_rolled_back(self, ds, image_id, tmp_path, monkeypatch):
        before = self._files(tmp_path)

        # Not bytes: the destination is opened (and created), the write fails.
        monkeypatch.setattr(ds, "get_image_bytes", lambda _id: object())
        with pytest.raises(TypeError):
            ds.replicate_image(image_id, 1)
        assert self._files(tmp_path) == before


class TestTrainingGate:
    """The gate refuses what the split could not divide, before a job starts."""

    @pytest.fixture
    def svc(self, tmp_path):
        cfg = SimpleNamespace(MIN_IMAGES=4, runs_dir=str(tmp_path / "runs"))
        svc = DatasetService(_DATASET_ID, str(tmp_path), config=cfg)
        svc.add_class("cap")
        self.ids = [svc.add_image(b"img%d" % n).image_id for n in range(4)]
        return svc

    def _label(self, svc, image_id):
        svc.set_labels(image_id, [Box(0, 0.5, 0.5, 0.2, 0.2)])

    def test_one_labeled_image_leaves_nothing_to_validate_on(self, svc):
        self._label(svc, self.ids[0])
        with pytest.raises(DatasetError, match="at least 2 different images"):
            svc.validate_for_training()
        with pytest.raises(DatasetError, match="at least 2 different images"):
            svc.build_split("job-1")
        self._label(svc, self.ids[1])
        svc.validate_for_training()
        split = svc.build_split("job-2")
        assert (split.train_count, split.valid_count) == (1, 1)

    def test_replicas_count_for_the_minimum_but_not_as_a_second_image(self, svc):
        self._label(svc, self.ids[0])
        for image_id in self.ids[1:]:
            svc.delete_image(image_id)
        with pytest.raises(DatasetError, match="At least 4 images"):
            svc.validate_for_training()
        svc.replicate_image(self.ids[0], 3)
        with pytest.raises(DatasetError, match="replicas do not count"):
            svc.validate_for_training()


class TestRemoveClassExpectedName:
    def test_a_repeated_removal_never_takes_the_next_class(self, ds, tmp_path):
        _write_classes(tmp_path, ["A", "B", "C"])
        image_id = ds.add_image(b"img").image_id
        ds.set_labels(image_id, [Box(2, 0.5, 0.5, 0.2, 0.2)])
        assert ds.remove_class(1, "B") == ["A", "C"]
        with pytest.raises(DatasetError, match="class 1 is now 'C', not 'B'"):
            ds.remove_class(1, "B")
        assert ds.get_classes() == ["A", "C"]
        assert [b.class_id for b in ds.get_labels(image_id)] == [1]

    def test_without_a_name_the_index_decides(self, ds, tmp_path):
        _write_classes(tmp_path, ["A", "B"])
        assert ds.remove_class(0) == ["B"]


class TestClassesResolvedByName:
    """A record names a class; the dataset's entry may carry a display colour."""

    @staticmethod
    def _dataset(tmp_path, classes, task="detect"):
        ds = DatasetService("d1", str(tmp_path / "d1"), config=SimpleNamespace(MIN_IMAGES=1))
        ds.write_meta("d1", geometry={"native": True}, task=task)
        for name in classes:
            ds.add_class(name)
        return ds

    @staticmethod
    def _add(ds, name, task="detect"):
        """Add an image labeled ``name``; returns the class id it was given."""
        ok, buf = cv2.imencode(".jpg", np.zeros((40, 60, 3), np.uint8))
        assert ok
        jpeg = buf.tobytes()
        if task == "segment":
            ring = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.8], [0.1, 0.8]]
            entry = ds.add_labeled_image(jpeg, [], polygons=[NamedPolygon(name, ring)])
            return ds.get_polygons(entry.image_id)[0].class_id
        if task in ("classify", "face"):
            return ds.add_labeled_image(jpeg, [], image_class=name).image_class
        entry = ds.add_labeled_image(jpeg, [NamedBox(name, 0.5, 0.5, 0.2, 0.2)])
        return ds.get_labels(entry.image_id)[0].class_id

    @pytest.mark.parametrize("task", ["detect", "segment", "classify", "face"])
    @pytest.mark.parametrize("stored, incoming", [
        ("Cap #12abef", "Cap"),
        ("Cap", "Cap #12abef"),
        ("Cap #12abef", "Cap #ff0000"),
        ("Cap #fff", "Cap"),
    ])
    def test_a_display_colour_does_not_make_another_class(self, tmp_path, task, stored, incoming):
        ds = self._dataset(tmp_path, ["Box", stored], task)
        assert self._add(ds, incoming, task) == 1
        assert ds.get_classes() == ["Box", stored], "the entry keeps its text"

    def test_the_colour_given_by_a_rename_is_kept(self, tmp_path):
        ds = self._dataset(tmp_path, ["Cap"])
        ds.rename_class(0, "Cap #12abef")
        assert self._add(ds, "Cap") == 0
        assert ds.get_classes() == ["Cap #12abef"]

    @pytest.mark.parametrize("stored, incoming", [
        ("Cap", "cap"), ("item #3", "item"), ("item", "item #3"), ("Cap", "Bottle")])
    def test_another_name_is_another_class(self, tmp_path, stored, incoming):
        ds = self._dataset(tmp_path, [stored])
        assert self._add(ds, incoming) == 1
        assert ds.get_classes() == [stored, incoming]

    def test_two_colours_of_a_new_name_in_one_image_are_one_class(self, tmp_path):
        ds = self._dataset(tmp_path, [])
        ok, buf = cv2.imencode(".jpg", np.zeros((40, 60, 3), np.uint8))
        assert ok
        ds.add_labeled_image(buf.tobytes(), [NamedBox("Cap #111111", 0.3, 0.3, 0.1, 0.1),
                                             NamedBox("Cap #222222", 0.7, 0.7, 0.1, 0.1)])
        assert ds.get_classes() == ["Cap #111111"]

    def test_a_dataset_already_split_prefers_the_exact_entry_or_refuses(self, tmp_path):
        ds = self._dataset(tmp_path, ["Cap #111111", "Cap #222222"])
        assert self._add(ds, "Cap #222222") == 1
        images = len(ds.list_images())
        with pytest.raises(DatasetError, match="several classes"):
            self._add(ds, "Cap")
        assert ds.get_classes() == ["Cap #111111", "Cap #222222"]
        assert len(ds.list_images()) == images


class TestSavesAcrossARemoval:
    """Class ids only mean something at a class revision: a save from before a
    removal its author has not heard of must not land on another class."""

    @pytest.fixture
    def abc(self, tmp_path):
        ds = DatasetService("d1", str(tmp_path / "d1"), config=SimpleNamespace(MIN_IMAGES=1))
        for name in ("A", "B", "C"):
            ds.add_class(name)
        return ds, ds.add_image(b"jpeg").image_id

    @staticmethod
    def _names(ds, image_id):
        classes = ds.get_classes()
        return [classes[b.class_id] for b in ds.get_labels(image_id)]

    @staticmethod
    def _boxes(*ids):
        return [Box(i, 0.5, 0.5, 0.2, 0.2) for i in ids]

    def test_an_edit_queued_before_a_lost_removal_keeps_its_class(self, abc):
        # Regression: the pending box of B, id 1, was stored as C.
        ds, image = abc
        ds.remove_class(0, "A")
        ds.set_labels(image, self._boxes(1), revision=0)
        assert self._names(ds, image) == ["B"]

    def test_the_removed_class_goes_from_the_save_too(self, abc):
        ds, image = abc
        ds.remove_class(1)
        ds.set_labels(image, self._boxes(0, 1, 2), revision=0)
        assert self._names(ds, image) == ["A", "C"]

    def test_a_second_client_changing_the_list_is_followed(self, abc):
        ds, image = abc
        ds.remove_class(0)              # this client's, answer lost
        ds.rename_class(1, "C2")        # another client's changes
        ds.remove_class(0)
        ds.add_class("D")
        ds.set_labels(image, self._boxes(1, 2), revision=0)
        assert self._names(ds, image) == ["C2"], "B is gone, C has a new name"

    def test_a_save_from_the_current_list_is_stored_as_it_is(self, abc):
        ds, image = abc
        ds.remove_class(0)
        ds.set_labels(image, self._boxes(1), revision=1)
        assert self._names(ds, image) == ["C"]
        ds.set_labels(image, self._boxes(0))    # a client that does not say
        assert self._names(ds, image) == ["B"]

    def test_an_unknown_revision_changes_nothing(self, abc):
        ds, image = abc
        ds.set_labels(image, self._boxes(1))
        with pytest.raises(DatasetError, match="open the dataset again"):
            ds.set_labels(image, self._boxes(0), revision=1)
        assert self._names(ds, image) == ["B"]

    @pytest.mark.parametrize("task", ["classify", "segment"])
    def test_image_classes_and_polygons_are_moved_as_well(self, tmp_path, task):
        ds = DatasetService("d2", str(tmp_path / "d2"), config=SimpleNamespace(MIN_IMAGES=1))
        ds.write_meta("d2", geometry={"native": True}, task=task)
        for name in ("A", "B", "C"):
            ds.add_class(name)
        ok, buf = cv2.imencode(".jpg", np.zeros((40, 60, 3), np.uint8))
        assert ok
        image = ds.add_image(buf.tobytes()).image_id
        ds.remove_class(0)
        ring = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.8], [0.1, 0.8]]
        if task == "classify":
            ds.set_labels(image, [], image_class=1, revision=0)
            assert ds.read_labels(image)[2:] == (0, 1)
            ds.set_labels(image, [], image_class=0, revision=0)
            assert ds.get_image_class(image) is None
        else:
            ds.set_labels(image, [], polygons=[Polygon(0, ring), Polygon(2, ring)], revision=0)
            assert [p.class_id for p in ds.get_polygons(image)] == [1]

    def test_a_rename_from_an_older_list_names_the_same_class(self, abc):
        ds, _ = abc
        ds.remove_class(0)
        assert ds.rename_class(1, "Bolt", revision=0) == ["Bolt", "C"]
        with pytest.raises(DatasetError, match="removed"):
            ds.rename_class(0, "X", revision=0)

    def test_the_log_survives_a_restart_and_an_interrupted_switch(self, abc, monkeypatch):
        ds, image = abc
        root = ds._root
        ds.set_labels(image, self._boxes(2))
        ds.remove_class(0)
        real = os.replace

        def cut(src, dst):
            if dst == ds._classes_file:     # the switch, after its commit point
                raise OSError("power cut")
            return real(src, dst)

        monkeypatch.setattr(dataset_service.os, "replace", cut)
        with pytest.raises(OSError, match="power cut"):
            ds.remove_class(0)
        monkeypatch.undo()
        again = DatasetService("d1", root, config=SimpleNamespace(MIN_IMAGES=1))
        assert again.class_list() == (["C"], [0, 0])
        assert self._names(again, image) == ["C"]

    def test_a_removal_that_was_not_committed_leaves_no_entry(self, abc, monkeypatch):
        ds, _ = abc

        def refuse(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr(dataset_service.os, "rename", refuse)
        with pytest.raises(OSError, match="disk full"):
            ds.remove_class(0)
        monkeypatch.undo()
        assert ds.class_list() == (["A", "B", "C"], [])
