# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for DatasetRegistry lifecycle (create/list/get/delete)."""
from types import SimpleNamespace

import pytest
from service.config import Config
from service.dataset_registry import DatasetRegistry
from service.dataset_service import DatasetError, DatasetService


@pytest.fixture
def registry(tmp_path):
    cfg = Config()
    cfg.DATA_DIR = str(tmp_path)
    return DatasetRegistry(cfg, event_service=None)


class TestCheckId:
    def test_rejects_invalid_id(self):
        for bad in ("", "UPPER", "has space"):
            with pytest.raises(DatasetError):
                DatasetRegistry._check_id(bad)


class TestCreateListGet:
    def test_create_then_list(self, registry):
        meta = registry.create("My Dataset")
        assert meta["name"] == "My Dataset"
        listed = registry.list()
        assert len(listed) == 1
        assert listed[0]["dataset_id"] == meta["dataset_id"]

    def test_get_returns_service(self, registry):
        meta = registry.create("D1")
        ds = registry.get(meta["dataset_id"])
        assert ds.dataset_id == meta["dataset_id"]

    def test_get_unknown_raises(self, registry):
        with pytest.raises(DatasetError):
            registry.get("11111111-1111-1111-1111-111111111111")

    def test_create_rejects_invalid_name(self, registry):
        with pytest.raises(DatasetError):
            registry.create("bad/name")


class TestRenameDelete:
    def test_rename(self, registry):
        meta = registry.create("Old")
        renamed = registry.rename(meta["dataset_id"], "New")
        assert renamed["name"] == "New"

    def test_delete(self, registry):
        meta = registry.create("Doomed")
        registry.delete(meta["dataset_id"])
        assert registry.list() == []

    def test_a_rename_that_lost_the_race_to_a_delete_does_not_resurrect_the_dataset(
            self, registry, tmp_path):
        # The rename fetched its handle, then the delete ran to completion.
        meta = registry.create("Doomed")
        handle = registry.get(meta["dataset_id"])
        registry.delete(meta["dataset_id"])

        with pytest.raises(DatasetError, match="not found"):
            handle.rename("Back from the dead")
        root = tmp_path / "datasets" / meta["dataset_id"]
        assert not root.exists()

        cfg = Config()
        cfg.DATA_DIR = str(tmp_path)
        assert DatasetRegistry(cfg, event_service=None).list() == []

    def test_every_write_through_a_deleted_handle_is_refused(self, registry, tmp_path):
        meta = registry.create("Doomed")
        handle = registry.get(meta["dataset_id"])
        registry.delete(meta["dataset_id"])
        for write in (lambda: handle.write_meta("x"), lambda: handle._save_classes(["a"]),
                      lambda: handle.add_image(b"jpeg"), lambda: handle.set_cover("ab")):
            with pytest.raises(DatasetError):
                write()
        assert not (tmp_path / "datasets" / meta["dataset_id"]).exists()

    def test_a_delete_waits_for_a_write_in_flight(self, registry, tmp_path):
        import threading
        meta = registry.create("Busy")
        handle = registry.get(meta["dataset_id"])
        done = threading.Event()
        with handle.exclusive():  # a write holds the dataset
            worker = threading.Thread(
                target=lambda: (registry.delete(meta["dataset_id"]), done.set()))
            worker.start()
            assert not done.wait(0.2), "the delete ran under a write in flight"
            handle.rename("Renamed first")
        worker.join(5.0)
        assert done.is_set() and registry.list() == []
        assert not (tmp_path / "datasets" / meta["dataset_id"]).exists()

    def test_delete_unknown_raises(self, registry):
        with pytest.raises(DatasetError):
            registry.delete("11111111-1111-1111-1111-111111111111")


class TestReloadFromDisk:
    def test_datasets_rescanned_by_new_registry(self, tmp_path):
        cfg = Config()
        cfg.DATA_DIR = str(tmp_path)
        r1 = DatasetRegistry(cfg, event_service=None)
        r1.create("Persisted")
        # A fresh registry over the same data dir rescans the dataset.
        r2 = DatasetRegistry(cfg, event_service=None)
        assert len(r2.list()) == 1
        assert r2.list()[0]["name"] == "Persisted"


class TestGeometry:
    def _registry(self, tmp_path, dataset_img_size):
        cfg = Config()
        cfg.DATA_DIR = str(tmp_path)
        cfg.DATASET_IMG_SIZE = dataset_img_size
        return DatasetRegistry(cfg, event_service=None)

    def test_default_config_creates_native_datasets(self, registry):
        meta = registry.create("Native")
        assert registry.get(meta["dataset_id"]).geometry() == {"native": True}
        assert registry.get(meta["dataset_id"]).info()["geometry"] == {"native": True}

    def test_letterbox_config_creates_letterbox_640_datasets(self, tmp_path):
        reg = self._registry(tmp_path, 640)
        meta = reg.create("Boxed")
        assert reg.get(meta["dataset_id"]).geometry() == {"letterbox": 640}

    def test_guard_refuses_a_dataset_from_the_other_geometry(self, tmp_path):
        boxed = self._registry(tmp_path, 640).create("Boxed")
        native_reg = self._registry(tmp_path, 0)
        with pytest.raises(DatasetError, match="TRAIN_DATASET_IMG_SIZE=640"):
            native_reg.get(boxed["dataset_id"]).check_geometry(
                native_reg._config.DATASET_IMG_SIZE)
        fresh = native_reg.create("Native")
        native_reg.get(fresh["dataset_id"]).check_geometry(0)

    def test_legacy_migration_records_letterbox_640_even_in_native_mode(self, tmp_path):
        cfg = Config()
        cfg.DATA_DIR = str(tmp_path)
        cfg.DATASET_IMG_SIZE = 0
        legacy = tmp_path / "dataset"
        (legacy / "images").mkdir(parents=True)
        (legacy / "labels").mkdir()
        reg = DatasetRegistry(cfg, event_service=None)
        (meta,) = reg.list()
        assert meta["name"] == "Default"
        assert reg.get(meta["dataset_id"]).geometry() == {"letterbox": 640}

    def test_import_uses_the_dataset_geometry_not_the_model_size(self, tmp_path,
                                                                 monkeypatch):
        import zipfile

        import cv2
        import numpy as np
        from service import dataset_registry

        seen = {}

        def fake_import(zip_path, dest_dir, img_size=640, max_total_mb=512, task="detect"):
            seen["img_size"] = img_size
            seen["task"] = task
            import os
            os.makedirs(os.path.join(dest_dir, "images"), exist_ok=True)
            os.makedirs(os.path.join(dest_dir, "labels"), exist_ok=True)
            return ["cap"], 0

        monkeypatch.setattr(dataset_registry, "import_dataset_zip", fake_import)
        cfg = Config()
        cfg.DATA_DIR = str(tmp_path)
        cfg.IMG_SIZE = 1280
        cfg.DATASET_IMG_SIZE = 0
        reg = DatasetRegistry(cfg, event_service=None)
        zip_path = tmp_path / "ds.zip"
        with zipfile.ZipFile(zip_path, "w") as z:
            ok, buf = cv2.imencode(".jpg", np.zeros((8, 8, 3), dtype=np.uint8))
            assert ok
            z.writestr("images/a.jpg", buf.tobytes())
        meta = reg.import_zip("Imported", str(zip_path))
        assert seen["img_size"] == 0
        assert reg.get(meta["dataset_id"]).geometry() == {"native": True}


class TestFreezeDeleteRace:
    """One lock owns the frozen transition: a delete can
    never interleave between a job validating a dataset and freezing it."""

    def test_a_frozen_dataset_cannot_be_deleted(self, registry):
        meta = registry.create("D1")
        registry.freeze(meta["dataset_id"])
        with pytest.raises(DatasetError, match="locked"):
            registry.delete(meta["dataset_id"])
        # Still listed and intact.
        assert registry.get(meta["dataset_id"]) is not None

    def test_release_reopens_deletion(self, registry):
        meta = registry.create("D1")
        ds = registry.freeze(meta["dataset_id"])
        registry.release(ds)
        registry.delete(meta["dataset_id"])
        with pytest.raises(DatasetError):
            registry.get(meta["dataset_id"])

    def test_a_deleted_dataset_cannot_be_frozen(self, registry):
        meta = registry.create("D1")
        registry.delete(meta["dataset_id"])
        with pytest.raises(DatasetError, match="not found"):
            registry.freeze(meta["dataset_id"])

    def test_double_freeze_is_refused(self, registry):
        meta = registry.create("D1")
        registry.freeze(meta["dataset_id"])
        with pytest.raises(DatasetError, match="locked"):
            registry.freeze(meta["dataset_id"])

    def test_concurrent_freeze_and_delete_never_both_succeed(self, registry):
        import threading

        for _ in range(20):
            meta = registry.create("D1")
            dataset_id = meta["dataset_id"]
            barrier = threading.Barrier(2)
            outcomes = {}

            def freeze(dataset_id=dataset_id, barrier=barrier, outcomes=outcomes):
                barrier.wait()
                try:
                    registry.freeze(dataset_id)
                    outcomes["freeze"] = True
                except DatasetError:
                    outcomes["freeze"] = False

            def delete(dataset_id=dataset_id, barrier=barrier, outcomes=outcomes):
                barrier.wait()
                try:
                    registry.delete(dataset_id)
                    outcomes["delete"] = True
                except DatasetError:
                    outcomes["delete"] = False

            threads = [threading.Thread(target=freeze),
                       threading.Thread(target=delete)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(10)

            assert outcomes["freeze"] != outcomes["delete"], \
                "exactly one of freeze/delete may win"
            if outcomes["freeze"]:
                # The dataset survived; its directory must still exist for
                # the training job that claimed it.
                ds = registry.get(dataset_id)
                import os
                assert os.path.isdir(ds.root)
                registry.release(ds)
                registry.delete(dataset_id)

    def test_a_failed_rmtree_is_reported(self, registry, monkeypatch):
        import shutil as _shutil
        meta = registry.create("D1")

        def boom(path):
            raise OSError("file is busy")

        monkeypatch.setattr(_shutil, "rmtree", boom)
        with pytest.raises(DatasetError, match="could not be deleted"):
            registry.delete(meta["dataset_id"])

    def test_a_failed_rmtree_leaves_a_tombstone_that_a_restart_sweeps(
            self, registry, monkeypatch, tmp_path):
        import os
        import shutil as _shutil
        meta = registry.create("D1")
        real_rmtree = _shutil.rmtree

        def boom(path):
            raise OSError("file is busy")

        monkeypatch.setattr(_shutil, "rmtree", boom)
        with pytest.raises(DatasetError):
            registry.delete(meta["dataset_id"])
        # The dataset is gone from the registry and cannot come back as a
        # dataset: its directory is a dot-prefixed tombstone.
        assert registry.list() == []
        tombstones = [e for e in os.listdir(registry._config.datasets_dir)
                      if e.startswith(".deleting-")]
        assert len(tombstones) == 1
        assert os.path.isfile(os.path.join(
            registry._config.datasets_dir, tombstones[0], "meta.json"))
        monkeypatch.setattr(_shutil, "rmtree", real_rmtree)

        # A restart retries the deletion and does not register the tombstone.
        again = DatasetRegistry(registry._config, event_service=None)
        assert again.list() == []
        assert not any(e.startswith(".deleting-")
                       for e in os.listdir(registry._config.datasets_dir))

    def test_a_failed_rename_keeps_the_dataset_registered(self, registry, monkeypatch):
        import os
        meta = registry.create("D1")

        def boom(src, dst):
            raise OSError("read-only volume")

        monkeypatch.setattr(os, "rename", boom)
        with pytest.raises(DatasetError, match="could not be deleted"):
            registry.delete(meta["dataset_id"])
        # Retryable: the entry is still there and its files are untouched.
        registry.get(meta["dataset_id"])
        assert os.path.isdir(registry._dataset_root(meta["dataset_id"]))
        assert [d["name"] for d in registry.list()] == ["D1"]

    def test_scan_ignores_dot_directories(self, registry):
        import json
        import os
        stray = os.path.join(registry._config.datasets_dir, ".deleting-abc-123")
        os.makedirs(stray)
        with open(os.path.join(stray, "meta.json"), "w") as fh:
            json.dump({"name": "ghost"}, fh)
        # No rmtree here: the sweep runs in the constructor, so build one whose
        # sweep is a no-op by making the tombstone a regular dot-dir first.
        again = DatasetRegistry(registry._config, event_service=None)
        assert again.list() == []


class TestImportPublication:
    """An import becomes visible in one rename, metadata included; an
    interrupted one leaves only a staging directory, reclaimed at start."""

    def _zip(self, tmp_path):
        import zipfile

        import cv2
        import numpy as np
        zip_path = tmp_path / "upload.zip"
        ok, buf = cv2.imencode(".jpg", np.zeros((8, 8, 3), dtype=np.uint8))
        assert ok
        with zipfile.ZipFile(zip_path, "w") as z:
            z.writestr("data.yaml", "names: [cap]\n")
            z.writestr("images/a.jpg", buf.tobytes())
        return str(zip_path)

    def _fresh(self, tmp_path):
        cfg = Config()
        cfg.DATA_DIR = str(tmp_path)
        return DatasetRegistry(cfg, event_service=None)

    def test_the_published_directory_already_holds_its_metadata(
            self, registry, tmp_path, monkeypatch):
        import os

        from service import dataset_registry as mod
        seen = {}
        rename = os.rename

        def spying(src, dst):
            seen["meta_at_publish"] = os.path.isfile(os.path.join(src, "meta.json"))
            rename(src, dst)

        monkeypatch.setattr(mod.os, "rename", spying)
        meta = registry.import_zip("Imported", self._zip(tmp_path))
        assert seen["meta_at_publish"] is True
        assert meta["name"] == "Imported"
        assert [d["dataset_id"] for d in self._fresh(tmp_path).list()] == [meta["dataset_id"]]

    def test_a_metadata_failure_leaves_nothing_on_disk(self, registry, tmp_path, monkeypatch):
        import os

        from service.dataset_service import DatasetService

        def failing(self, *args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(DatasetService, "write_meta", failing)
        with pytest.raises(OSError):
            registry.import_zip("Imported", self._zip(tmp_path))
        assert os.listdir(tmp_path / "datasets") == []
        assert registry.list() == []

    def test_an_interrupted_import_is_reclaimed_at_start(self, registry, tmp_path):
        staging = tmp_path / "datasets" / ".import-11111111-1111-1111-1111-111111111111"
        (staging / "images").mkdir(parents=True)
        (staging / "images" / "a.jpg").write_bytes(b"x" * 1024)
        assert self._fresh(tmp_path).list() == []
        assert not staging.exists()


class TestScanCost:
    """Label files are read once per summary, and only for the dataset asked about."""

    @pytest.fixture
    def scans(self, monkeypatch):
        """Dataset ids in the order their images are listed."""
        calls = []
        real = DatasetService.list_images

        def spy(self):
            calls.append(self.dataset_id)
            return real(self)

        monkeypatch.setattr(DatasetService, "list_images", spy)
        return calls

    def test_info_and_meta_list_the_images_once(self, registry, scans):
        ds = registry.get(registry.create("D1")["dataset_id"])
        image_id = ds.add_image(b"img").image_id
        for summary in (ds.info, ds.meta):
            scans.clear()
            result = summary()
            assert (result["image_count"], result["cover_image_id"]) == (1, image_id)
            assert scans == [ds.dataset_id]

    def test_a_registry_change_never_reads_other_datasets(self, tmp_path, scans):
        cfg = Config()
        cfg.DATA_DIR = str(tmp_path)
        published = []
        events = SimpleNamespace(
            publish=lambda _type, keys, data: published.append(set(data["datasets"])))
        registry = DatasetRegistry(cfg, event_service=events)
        first = registry.create("D1")["dataset_id"]
        scans.clear()
        second = registry.create("D2")["dataset_id"]
        registry.rename(second, "D2b")
        registry.delete(second)
        assert first not in scans
        assert published == [{first}, {first, second}, {first, second}, {first}]
