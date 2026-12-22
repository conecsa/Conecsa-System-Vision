# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Split a dataset's photos into shards that can each be trained on.

Every participant of a federated round trains on its own shard and applies the
usual training gate to it, so a shard with too few images, or with nothing left
to validate on, fails the round on that device only. A photo travels with all
its copies, which makes the shares uneven: this module deals whole photos so
that every shard passes the gate, and says so when none of its attempts does.

Pure and deterministic for a seed: each shard is exported by its own request,
and all of them must come from the same partition.
"""
import random
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

#: Random dealing orders tried once the regular ones have failed.
_RANDOM_TRIES = 200


class PartitionError(Exception):
    """The photos cannot be dealt into shards that can each be trained on."""


@dataclass(frozen=True)
class Photo:
    """One photo with its copies: how many images it adds to a shard, and its
    label groups — the classes of a classification photo (several when its
    copies disagree), any one value for a labeled photo of another task, none
    for an unlabeled one."""
    images: int
    labels: FrozenSet[int] = frozenset()


def can_validate(photos: Sequence[Photo], by_class: bool) -> bool:
    """Whether a train/validation split of ``photos`` is possible: the rule of
    ``DatasetService._splittable_photos`` / ``_splittable_classes``."""
    if not by_class:
        return sum(1 for p in photos if p.labels) >= 2
    count = Counter(c for p in photos for c in p.labels)
    pure = {c for p in photos if len(p.labels) == 1 for c in p.labels}
    return sum(1 for c in pure if count[c] >= 2) >= 2


def partition(photos: Sequence[Photo], shards: int, min_images: int, by_class: bool,
              seed: str = "") -> List[List[int]]:
    """Deal ``photos`` into ``shards`` lists of their indexes, each with at
    least ``min_images`` images and enough labels to train and validate.

    ``by_class`` is a classification dataset. Shards are as even in images as
    whole photos allow, and photos of one size are dealt evenly by label.
    Raises :class:`PartitionError` when no order it tries works out. Those of
    the empty seed are always among them, so a dataset that passes without a
    seed (the check made before a run) passes with any.
    """
    _check_totals(photos, shards, min_images, by_class)
    for order_seed in dict.fromkeys((seed, "")):
        rng = random.Random(order_seed)
        order = list(range(len(photos)))
        rng.shuffle(order)
        by_size = sorted(order, key=lambda i: (-photos[i].images, _stratum(photos[i])))
        small_first = by_size[::-1]
        tries = [([], by_size),
                 (by_size, by_size),
                 (small_first, by_size)]
        for reserve_from, rest in tries:
            dealt = _deal(photos, shards, by_class, reserve_from, rest)
            if _usable(photos, dealt, min_images, by_class):
                return dealt
    rng = random.Random("")
    for _ in range(_RANDOM_TRIES):
        reserve_from = list(range(len(photos)))
        rng.shuffle(reserve_from)
        rest = sorted(range(len(photos)),
                      key=lambda i: -photos[i].images * rng.uniform(0.5, 1.0))
        dealt = _deal(photos, shards, by_class, reserve_from, rest, rng)
        if _usable(photos, dealt, min_images, by_class):
            return dealt
    raise PartitionError(
        f"The dataset could not be split into {shards} parts with at least {min_images} images "
        f"and {_LABEL_NEED[by_class]} each: the copies of a photo stay together. Add more "
        "different labeled images")


_LABEL_NEED = {False: "2 different labeled images",
               True: "2 classes with 2 different images"}


def _check_totals(photos: Sequence[Photo], shards: int, min_images: int,
                  by_class: bool) -> None:
    """The limits no dealing can get around, reported with their numbers."""
    images = sum(p.images for p in photos)
    if images < min_images * shards:
        raise PartitionError(
            f"The dataset needs at least {min_images * shards} images to be split into "
            f"{shards} parts of {min_images} (have {images})")
    if by_class:
        return
    labeled = sum(1 for p in photos if p.labels)
    needed = shards * 2
    if labeled < needed:
        raise PartitionError(
            f"The dataset needs at least {needed} different labeled images to be split into "
            f"{shards} parts of 2 (have {labeled}; copies do not count)")


def _stratum(photo: Photo) -> Tuple[int, ...]:
    """Photos dealt evenly among themselves; labeled ones come first."""
    return tuple(sorted(photo.labels)) or (1 << 32,)


def _usable(photos: Sequence[Photo], dealt: List[List[int]], min_images: int,
            by_class: bool) -> bool:
    return all(
        sum(photos[i].images for i in shard) >= min_images
        and can_validate([photos[i] for i in shard], by_class)
        for shard in dealt)


def _deal(photos: Sequence[Photo], shards: int, by_class: bool,
          reserve_from: Sequence[int], rest: Sequence[int],
          rng: Optional[random.Random] = None) -> List[List[int]]:
    """Give every shard the labeled photos it cannot do without, taken in the
    order of ``reserve_from`` (nothing when empty), then every other photo, in
    the order of ``rest``, to the shard with the fewest images so far. With
    ``rng`` the classes given to each shard are drawn by lot."""
    dealt: List[List[int]] = [[] for _ in range(shards)]
    images = [0] * shards
    strata: List[Counter] = [Counter() for _ in range(shards)]
    taken: Set[int] = set()

    def give(shard: int, i: int) -> None:
        dealt[shard].append(i)
        images[shard] += photos[i].images
        strata[shard][_stratum(photos[i])] += 1
        taken.add(i)

    if reserve_from:
        labeled = [i for i in reserve_from if photos[i].labels]
        if by_class:
            _reserve_classes(photos, shards, labeled, images, give, rng)
        else:
            for _ in range(2):
                for shard in sorted(range(shards), key=lambda s: images[s]):
                    i = next((i for i in labeled if i not in taken), None)
                    if i is not None:
                        give(shard, i)
    for i in rest:
        if i not in taken:
            stratum = _stratum(photos[i])
            give(min(range(shards), key=lambda s: (images[s], strata[s][stratum], s)), i)
    return dealt


def _reserve_classes(photos: Sequence[Photo], shards: int, labeled: Sequence[int],
                     images: List[int], give: Callable[[int, int], None],
                     rng: Optional[random.Random]) -> None:
    """Two photos of two classes for every shard: the classes with the most
    photos left first, so that none is used up while another has plenty (or,
    with ``rng``, any two that still have a pair)."""
    left: Dict[int, List[int]] = {}
    for i in labeled:
        if len(photos[i].labels) == 1:
            left.setdefault(next(iter(photos[i].labels)), []).append(i)
    for _ in range(shards):
        shard = min((s for s in range(shards) if images[s] == 0), default=0)
        pairs = [c for c in sorted(left) if len(left[c]) >= 2]
        if rng is None:
            pairs.sort(key=lambda c: -len(left[c]))
        else:
            rng.shuffle(pairs)
        for c in pairs[:2]:
            for _ in range(2):
                give(shard, left[c].pop(0))
