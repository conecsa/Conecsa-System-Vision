# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Registry of working datasets under {DATA_DIR}/datasets/{dataset_id}/.

Owns dataset lifecycle (create/rename/delete/import) and hands out the
per-dataset DatasetService instances; everything dataset-scoped (images,
labels, classes, splits, freezing) lives on those instances. On first start
the pre-multi-dataset layout at {DATA_DIR}/dataset is migrated in place
(same-volume rename) as a dataset named "Default".
"""
import logging
import os
import shutil
import threading
import time
import uuid
from typing import Dict, List

from conecsa_common.atomic import fsync_dir

from .config import Config
from .dataset_import import import_dataset_zip
from .dataset_service import (
    DatasetError,
    DatasetService,
    geometry_for,
    validate_dataset_name,
)

logger = logging.getLogger(__name__)

# A dataset being deleted is renamed to this prefix first (see delete()).
_TOMBSTONE_PREFIX = ".deleting-"
# A dataset being imported is built under this prefix (see import_zip()).
_STAGING_PREFIX = ".import-"


class DatasetRegistry:
    """Tracks the datasets on disk (list/create/rename/delete) under the data dir.

    Migrates any legacy single-dataset layout, scans for existing datasets, and
    publishes invalidation events on mutation.
    """

    def __init__(self, config: Config, event_service=None) -> None:
        self._config = config
        self._events = event_service
        self._lock = threading.Lock()
        self._datasets: Dict[str, DatasetService] = {}
        os.makedirs(config.datasets_dir, exist_ok=True)
        os.makedirs(config.runs_dir, exist_ok=True)
        self._migrate_legacy()
        self._sweep_tombstones()
        self._sweep_staging()
        self._scan()

    # ── startup ───────────────────────────────────────────────────────────────

    def _migrate_legacy(self) -> None:
        """Move the pre-registry single-dataset directory into the registry as "Default"."""
        legacy = self._config.legacy_dataset_dir
        if not os.path.isdir(legacy):
            return
        dataset_id = str(uuid.uuid4())
        dst = self._dataset_root(dataset_id)
        os.rename(legacy, dst)  # same volume: atomic; legacy gone afterwards
        fsync_dir(self._config.datasets_dir)
        ds = DatasetService(dataset_id, dst, self._config)
        # No geometry argument: the legacy layout only ever held 640×640
        # letterboxed images, whatever DATASET_IMG_SIZE says now.
        ds.write_meta("Default")
        logger.info("Migrated legacy dataset %s -> %s", legacy, dst)

    def _sweep_tombstones(self) -> None:
        """Remove datasets whose deletion did not finish (see delete()).

        A tombstone is unregistered already, so this is the retry for a
        deletion whose rmtree failed: every restart tries again until the
        directory is gone.
        """
        for entry in os.listdir(self._config.datasets_dir):
            if not entry.startswith(_TOMBSTONE_PREFIX):
                continue
            path = os.path.join(self._config.datasets_dir, entry)
            try:
                shutil.rmtree(path)
                logger.info("Removed leftover dataset tombstone %s", entry)
            except OSError as exc:
                logger.warning("Dataset tombstone %s still cannot be removed: %s", entry, exc)

    def _sweep_staging(self) -> None:
        """Reclaim imports that a stop interrupted (see import_zip()).

        A staging directory only exists while its import runs, and no import
        survives a restart, so whatever is left at start-up is an abandoned
        copy of the uploaded images holding storage nobody can see.
        """
        for entry in os.listdir(self._config.datasets_dir):
            if not entry.startswith(_STAGING_PREFIX):
                continue
            path = os.path.join(self._config.datasets_dir, entry)
            try:
                shutil.rmtree(path)
                logger.info("Removed interrupted dataset import %s", entry)
            except OSError as exc:
                logger.warning("Interrupted dataset import %s cannot be removed: %s", entry, exc)

    def _scan(self) -> None:
        """Scan."""
        for entry in os.listdir(self._config.datasets_dir):
            root = os.path.join(self._config.datasets_dir, entry)
            if entry.startswith("."):
                continue  # staging dirs (.import-*), tombstones (.deleting-*)
            if not os.path.isfile(os.path.join(root, "meta.json")):
                continue  # strays
            try:
                self._check_id(entry)
            except DatasetError:
                logger.warning("Skipping dataset dir with invalid id: %s", entry)
                continue
            self._datasets[entry] = DatasetService(entry, root, self._config)
        logger.info("Dataset registry loaded %d dataset(s)", len(self._datasets))

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _check_id(dataset_id: str) -> None:
        """Check id."""
        if not dataset_id or not all(c in "0123456789abcdef-" for c in dataset_id):
            raise DatasetError(f"Invalid dataset id '{dataset_id}'")

    def _dataset_root(self, dataset_id: str) -> str:
        """Dataset root."""
        self._check_id(dataset_id)
        return os.path.join(self._config.datasets_dir, dataset_id)

    def _publish(self) -> None:
        """Announce that the dataset list changed.

        The event is an invalidation carrying ids only, in no particular
        order: their metadata would mean reading every label file of every
        dataset, on each create, rename and delete.
        """
        if self._events is None:
            return
        with self._lock:
            dataset_ids = list(self._datasets)
        try:
            self._events.publish(
                "datasets_changed", keys=["datasets"],
                data={"datasets": dataset_ids},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not publish datasets event: %s", exc)

    # ── public API ────────────────────────────────────────────────────────────

    def list(self) -> List[dict]:
        """List."""
        with self._lock:
            datasets = list(self._datasets.values())
        return sorted((ds.meta() for ds in datasets),
                      key=lambda m: m["created_at"])

    def get(self, dataset_id: str) -> DatasetService:
        """Get."""
        self._check_id(dataset_id)
        with self._lock:
            ds = self._datasets.get(dataset_id)
        if ds is None:
            raise DatasetError(f"Dataset '{dataset_id}' not found")
        return ds

    def _geometry(self) -> dict:
        """The storage geometry every new dataset is created with."""
        return geometry_for(self._config.DATASET_IMG_SIZE)

    def create(self, name: str, task: str = "detect") -> dict:
        """Create an empty dataset in the configured storage geometry.

        ``task`` (the device's application task, validated by the caller)
        is fixed for the dataset's lifetime.
        """
        name = validate_dataset_name(name)
        dataset_id = str(uuid.uuid4())
        root = self._dataset_root(dataset_id)
        ds = DatasetService(dataset_id, root, self._config)
        ds.write_meta(name, geometry=self._geometry(), task=task)
        with self._lock:
            self._datasets[dataset_id] = ds
        self._publish()
        return ds.meta()

    def rename(self, dataset_id: str, name: str) -> dict:
        """Rename."""
        ds = self.get(dataset_id)
        # One critical section for the write and the read-back: a delete
        # cannot land between them (it needs this lock) and a rename that
        # lost the race to one is refused by the handle.
        with ds.exclusive():
            ds.rename(name)
            meta = ds.meta()
        self._publish()
        return meta

    def freeze(self, dataset_id: str) -> DatasetService:
        """Atomically claim a dataset for a training job.

        The frozen check, the claim, and delete()'s frozen check all run
        under the registry lock — one owner for the transition, so a delete
        can never interleave between a job validating a dataset and freezing
        it.
        """
        self._check_id(dataset_id)
        with self._lock:
            ds = self._datasets.get(dataset_id)
            if ds is None:
                raise DatasetError(f"Dataset '{dataset_id}' not found")
            if ds.frozen:
                raise DatasetError("Dataset is locked while a training job is running")
            ds.frozen = True
            return ds

    def release(self, ds: DatasetService) -> None:
        """Release a dataset claimed by :meth:`freeze`."""
        with self._lock:
            ds.frozen = False

    def delete(self, dataset_id: str) -> None:
        """Delete a dataset: unregister it, then remove its files.

        The directory is first renamed to a tombstone (``.deleting-<id>-<uuid>``)
        under the lock, and only then is the entry dropped: a rename that
        fails leaves the dataset registered and retryable, while a successful
        one makes the dataset invisible to every reader at once — ``_scan``
        ignores dot-directories, so a tombstone can never come back as a
        dataset after a restart. The rmtree of the tombstone runs outside the
        lock; if it fails the error is reported and the next restart's
        ``_sweep_tombstones`` retries it.

        A caller may still hold the handle ``get()`` returned before the
        deletion (a rename, a label save). The dataset's own write lock is
        therefore held across the rename — any write in flight finishes
        first — and the handle is marked removed before the lock is
        released, so a write that was waiting is refused instead of
        recreating the directory, which the next start would load as a
        dataset with no images. Lock order is dataset, then registry; no
        path takes them the other way round.
        """
        ds = self.get(dataset_id)
        with ds.exclusive(), self._lock:
            if self._datasets.get(dataset_id) is not ds:
                raise DatasetError(f"Dataset '{dataset_id}' not found")
            if ds.frozen:
                raise DatasetError("Dataset is locked while a training job is running")
            root = self._dataset_root(dataset_id)
            tombstone = os.path.join(
                self._config.datasets_dir,
                f"{_TOMBSTONE_PREFIX}{dataset_id}-{uuid.uuid4().hex}")
            try:
                os.rename(root, tombstone)
                fsync_dir(self._config.datasets_dir)
            except FileNotFoundError:
                tombstone = None  # nothing on disk; just unregister
            except OSError as exc:
                raise DatasetError(f"Dataset could not be deleted: {exc}") from exc
            self._datasets.pop(dataset_id, None)
            ds.mark_removed()
        self._publish()
        if tombstone is None:
            return
        try:
            shutil.rmtree(tombstone)
        except OSError as exc:
            raise DatasetError(
                f"Dataset removed, but some files could not be deleted: {exc}"
            ) from exc

    def import_zip(self, name: str, zip_path: str, task: str = "detect") -> dict:
        """Validate + normalize an uploaded YOLO-format ZIP into a new dataset.

        The dataset is staged next to its final location, complete with its
        meta.json, and only becomes visible (registered) after one atomic
        rename: at every instant the final directory either does not exist or
        is a whole dataset the next start loads. A stop before the rename
        leaves only the staging directory, which ``_sweep_staging`` reclaims
        at start-up; a failure removes it here. Images are normalized into
        the configured storage geometry (``DATASET_IMG_SIZE``), which is
        recorded in the new dataset's meta.json with its ``task``; an archive
        labeled for another task is refused by the importer.
        """
        name = validate_dataset_name(name)
        dataset_id = str(uuid.uuid4())
        staging = os.path.join(self._config.datasets_dir, f"{_STAGING_PREFIX}{dataset_id}")
        try:
            import_dataset_zip(
                zip_path, staging,
                img_size=self._config.DATASET_IMG_SIZE,
                max_total_mb=self._config.MAX_DATASET_UPLOAD_MB,
                task=task,
            )
            # The metadata is part of what gets published: a directory of
            # images without it is skipped by the scan and never reclaimed.
            DatasetService(dataset_id, staging, self._config).write_meta(
                name, created_at=time.time(), geometry=self._geometry(), task=task)
            root = self._dataset_root(dataset_id)
            os.rename(staging, root)
            fsync_dir(self._config.datasets_dir)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        ds = DatasetService(dataset_id, root, self._config)
        with self._lock:
            self._datasets[dataset_id] = ds
        self._publish()
        return ds.meta()
