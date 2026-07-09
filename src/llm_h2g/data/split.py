from __future__ import annotations

from typing import List, Tuple

import numpy as np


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

