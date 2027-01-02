"""Conformal risk-control threshold helper for false-negative-sensitive cardiac screening."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def select_recall_threshold(
    probs_abnormal: Sequence[float],
    labels: Sequence[int],
    *,
    min_recall: float = 0.90,
) -> Dict[str, float]:
    """Select highest probability threshold achieving target Abnormal recall (sensitivity)."""
    p = np.asarray(probs_abnormal, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if not np.any(y == 1):
        raise ValueError("Need at least one positive label (1) to compute recall")
    best_thr = 0.0
    best_rec = 1.0
    best_fpr = 1.0
    for thr in np.linspace(0.0, 1.0, 101):
        pred = p >= thr
        rec = float(np.mean(pred[y == 1]))
        fpr = float(np.mean(pred[y == 0])) if np.any(y == 0) else 0.0
        if rec >= min_recall and thr >= best_thr:
            best_thr, best_rec, best_fpr = float(thr), rec, fpr
    return {
        "threshold": round(best_thr, 3),
        "achieved_recall": round(best_rec, 4),
        "false_positive_rate": round(best_fpr, 4),
    }
