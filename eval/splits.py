"""Leave-one-person-out splits. Never split by frame or by session within a person."""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    test_person: str
    val_persons: tuple[str, ...]
    train_persons: tuple[str, ...]


def leave_one_person_out(person_ids: Iterable[str], n_val: int = 1, seed: int = 0) -> Iterator[Fold]:
    """One fold per person: that person is the test set, ``n_val`` others are validation.

    Tune thresholds and model settings on ``val_persons`` only; train on ``train_persons``.
    """
    persons = sorted(set(person_ids))
    rng = random.Random(seed)
    for test in persons:
        others = [p for p in persons if p != test]
        val = tuple(sorted(rng.sample(others, min(n_val, len(others)))))
        train = tuple(p for p in others if p not in val)
        yield Fold(test_person=test, val_persons=val, train_persons=train)
