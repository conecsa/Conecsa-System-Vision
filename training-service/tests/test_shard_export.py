# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Unit tests for the deterministic IID shard export (federated training)."""
import json
import os
import zipfile
from types import SimpleNamespace

import pytest
from service.dataset_service import Box, DatasetError, DatasetService
from service.shard_partition import PartitionError, Photo, can_validate, partition

_DATASET_ID = "0123abcd-4567-89ab-cdef-000000000000"


@pytest.fixture
def ds(tmp_path):
    service = DatasetService(_DATASET_ID, str(tmp_path), config=SimpleNamespace(MIN_IMAGES=2))
    (tmp_path / "classes.json").write_text(json.dumps(["cap", "bottle"]))
    for i in range(10):
        entry = service.add_image(f"jpeg-{i}".encode())
        # Leave some unlabeled so shards mix labeled and unlabeled.
        if i % 5 != 4:
            service.set_labels(entry.image_id, [Box(0, 0.5, 0.5, 0.2, 0.2)])
    return service


def _shard_images(ds, tmp_path, num_shards, index, seed):
    dest = str(tmp_path / f"shard-{index}.zip")
    ds.export_zip(dest, num_shards=num_shards, shard_index=index, seed=seed)
    with zipfile.ZipFile(dest) as zf:
        return {n for n in zf.namelist() if n.startswith("images/")}, dest


class TestShardExport:
    def test_shards_partition_the_dataset(self, ds, tmp_path):
        shards = [_shard_images(ds, tmp_path, 3, i, "seed")[0] for i in range(3)]
        union = set().union(*shards)
        full = {f"images/{e.image_id}.jpg" for e in ds.list_images()}
        assert union == full
        for i in range(3):
            for j in range(i + 1, 3):
                assert not shards[i] & shards[j], "shards must be disjoint"

    def test_shard_sizes_differ_by_at_most_one(self, ds, tmp_path):
        sizes = [len(_shard_images(ds, tmp_path, 3, i, "seed")[0]) for i in range(3)]
        assert max(sizes) - min(sizes) <= 1

    def test_copies_of_a_photo_share_a_shard(self, ds, tmp_path):
        for e in ds.list_images():
            if e.labeled:
                ds.replicate_image(e.image_id, 4)
        photos, copies = [], []
        for i in range(3):
            _, dest = _shard_images(ds, tmp_path, 3, i, "seed")
            with zipfile.ZipFile(dest) as zf:
                content = [zf.read(n) for n in zf.namelist() if n.startswith("images/")]
            photos.append(set(content))
            copies.append(len(content))
        assert sum(copies) == 42 and sum(map(len, photos)) == 10
        assert len(set().union(*photos)) == 10, "a photo is in two shards"
        # Originals stay balanced, and the replicated photos are spread out.
        assert max(map(len, photos)) - min(map(len, photos)) <= 1
        assert max(copies) - min(copies) <= 5

    def test_same_seed_is_deterministic(self, ds, tmp_path):
        first, _ = _shard_images(ds, tmp_path, 4, 1, "seed-a")
        again, _ = _shard_images(ds, tmp_path, 4, 1, "seed-a")
        assert first == again

    def test_different_seed_reshuffles(self, ds, tmp_path):
        # Two seeds may well agree on so few images; that eight of them all do
        # would mean the seed is not used.
        shards = {frozenset(_shard_images(ds, tmp_path, 2, 0, f"seed-{n}")[0])
                  for n in range(8)}
        assert len(shards) > 1

    def test_shard_yaml_keeps_full_class_list(self, ds, tmp_path):
        _, dest = _shard_images(ds, tmp_path, 3, 0, "seed")
        with zipfile.ZipFile(dest) as zf:
            yaml = zf.read("data.yaml").decode()
        assert "nc: 2" in yaml
        assert "'cap', 'bottle'" in yaml

    def test_full_export_unchanged_without_shards(self, ds, tmp_path):
        dest = str(tmp_path / "full.zip")
        count = ds.export_zip(dest)
        assert count == 10
        with zipfile.ZipFile(dest) as zf:
            images = [n for n in zf.namelist() if n.startswith("images/")]
        assert len(images) == 10


class TestShardsPassTheTrainingGate:
    """Each participant applies the gate to its own shard."""

    @staticmethod
    def _dataset(path, copies, labeled=None, min_images=20):
        """A dataset with one photo per entry of ``copies`` (that many images),
        the first ``labeled`` of them labeled (all by default)."""
        ds = DatasetService(_DATASET_ID, str(path), SimpleNamespace(MIN_IMAGES=min_images))
        (path / "classes.json").write_text(json.dumps(["cap"]))
        for i, count in enumerate(copies):
            for _ in range(count):
                entry = ds.add_image(b"photo-%d" % i)
                if labeled is None or i < labeled:
                    ds.set_labels(entry.image_id, [Box(0, 0.5, 0.5, 0.2, 0.2)])
        return ds

    @staticmethod
    def _received(path, ds, shards, index, seed="s"):
        """The shard as the device that imports it holds it."""
        dest = str(path / "shard.zip")
        ds.export_zip(dest, num_shards=shards, shard_index=index, seed=seed)
        root = path / f"{shards}-{index}"
        os.makedirs(root)
        with zipfile.ZipFile(dest) as zf:
            zf.extractall(root)
        (root / "classes.json").write_text(json.dumps(["cap"]))
        return DatasetService(_DATASET_ID, str(root), ds._config)

    def test_a_photo_with_many_copies_leaves_the_other_shard_enough(self, tmp_path):
        # Regression: 40 images were cut into 25 and 15.
        ds = self._dataset(tmp_path, [11] + [1] * 29)
        ds.check_shards(2)
        shards = [self._received(tmp_path, ds, 2, i) for i in range(2)]
        assert [len(s.list_images()) for s in shards] == [20, 20]
        for shard in shards:
            shard.validate_for_training()

    def test_a_single_photo_filling_a_shard_gets_company_to_validate_on(self, tmp_path):
        ds = self._dataset(tmp_path, [60] + [1] * 25, labeled=5)
        for i in range(2):
            self._received(tmp_path, ds, 2, i).validate_for_training()

    def test_the_shards_cut_after_a_participant_drops_pass_too(self, tmp_path):
        ds = self._dataset(tmp_path, [25, 11, 7] + [1] * 30, labeled=8)
        for shards in (3, 2):
            for i in range(shards):
                self._received(tmp_path, ds, shards, i).validate_for_training()

    @pytest.mark.parametrize("copies, labeled, reason", [
        ([1] * 39, None, "at least 40 images"),
        ([10] * 4, 3, "4 different labeled images"),
        ([30, 5, 5, 5], None, "could not be split"),   # one photo is most of it
    ])
    def test_an_impossible_split_is_refused(self, tmp_path, copies, labeled, reason):
        ds = self._dataset(tmp_path, copies, labeled)
        with pytest.raises(DatasetError, match=reason):
            ds.check_shards(2)
        dest = tmp_path / "shard.zip"
        with pytest.raises(DatasetError, match=reason):
            ds.export_zip(str(dest), num_shards=2, shard_index=0, seed="s")
        assert not dest.exists()

    def test_what_the_check_accepts_every_seed_can_export(self, tmp_path):
        ds = self._dataset(tmp_path, [9, 8, 7, 6, 5, 5] + [1] * 2)
        ds.check_shards(2)
        for seed in range(30):
            sizes = [len(s) for s in ds._shards_locked(2, f"fed-{seed}")]
            assert sum(sizes) == 42 and min(sizes) >= 20


class TestClassPartition:
    """The rule for classifiers: two classes with two photos in every shard."""

    def test_skewed_classes_reach_every_shard(self):
        photos = ([Photo(1, frozenset({0}))] * 50 + [Photo(1, frozenset({1}))] * 4
                  + [Photo(12, frozenset({0}))])
        for shard in partition(photos, 2, 20, by_class=True, seed="s"):
            assert can_validate([photos[i] for i in shard], by_class=True)
            assert sum(photos[i].images for i in shard) == 33

    def test_different_pairs_of_classes_are_enough(self):
        photos = [Photo(1, frozenset({c})) for c in range(4) for _ in range(2)]
        for shard in partition(photos, 2, 4, by_class=True, seed="s"):
            assert can_validate([photos[i] for i in shard], by_class=True)

    def test_a_class_with_too_few_photos_is_refused(self):
        photos = [Photo(1, frozenset({0}))] * 50 + [Photo(1, frozenset({1}))] * 3
        with pytest.raises(PartitionError, match="2 classes"):
            partition(photos, 2, 20, by_class=True)

    def test_a_photo_in_two_classes_cannot_validate(self):
        both = Photo(2, frozenset({0, 1}))
        assert not can_validate([both, both], by_class=True)
        assert can_validate([both, Photo(1, frozenset({0})), Photo(1, frozenset({1}))],
                            by_class=True)
