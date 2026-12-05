from __future__ import annotations

import random
from typing import List, Sequence, Tuple

import numpy as np


def make_cold_start_folds(
    pair_herbs: Sequence[str], n_splits: int, seed: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    # HGHDA cold-start CV (util/dataSplit.py coldStartCrossValidation): folds are
    # disjoint herb groups; test fold = all pairs whose herb belongs to the group.
    herbs = sorted(set(pair_herbs))
    rng = random.Random(seed)
    rng.shuffle(herbs)
    fold_size = len(herbs) // n_splits
    pair_herbs = np.asarray(pair_herbs)
    result = []
    for i in range(n_splits):
        if i < n_splits - 1:
            test_herbs = set(herbs[i * fold_size : (i + 1) * fold_size])
        else:
            test_herbs = set(herbs[i * fold_size :])
        test_mask = np.asarray([h in test_herbs for h in pair_herbs])
        result.append((np.where(~test_mask)[0], np.where(test_mask)[0]))
    return result


def make_round_robin_folds(num_items: int, n_splits: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    # HGHDA-style folds (util/dataSplit.py crossValidation): record i is in test fold i % n_splits.
    all_idx = np.arange(num_items)
    result = []
    for fold_id in range(n_splits):
        test_mask = all_idx % n_splits == fold_id
        result.append((all_idx[~test_mask], all_idx[test_mask]))
    return result


def make_stratified_folds(labels: np.ndarray, n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]

    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        for fold_id, chunk in enumerate(np.array_split(idx, n_splits)):
            folds[fold_id].extend(chunk.tolist())

    all_idx = np.arange(len(labels))
    result = []
    for test_list in folds:
        test_idx = np.asarray(sorted(test_list), dtype=np.int64)
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]
        result.append((train_idx, test_idx))
    return result

