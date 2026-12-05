from __future__ import annotations

from typing import Dict

import numpy as np


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    # best F1 over all thresholds, same formula as the HGHDA evaluation
    precisions, recalls, _ = precision_recall_curve(y_true, y_score)
    f1_curve = 2 * precisions * recalls / (precisions + recalls + 1e-10)
    return {
        "auroc": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y_true, y_score)),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "best_f1": float(np.max(f1_curve)),
    }

