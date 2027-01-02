"""Subgroup fairness and parity diagnostics (TPR, FPR, equalized odds difference)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def _group_rates(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float | None]:
    pos = y_true == 1
    neg = y_true == 0
    tpr = float(np.mean(y_pred[pos] == 1)) if np.any(pos) else None
    fpr = float(np.mean(y_pred[neg] == 1)) if np.any(neg) else None
    return {
        "count": float(y_true.size),
        "positive_rate": round(float(np.mean(y_pred == 1)), 4),
        "tpr": round(tpr, 4) if tpr is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
    }


def evaluate_subgroup_fairness(
    labels: np.ndarray,
    preds: np.ndarray,
    groups: np.ndarray,
) -> Dict[str, object]:
    """Compute per-subgroup rates and max TPR/FPR disparity (equalized odds gap)."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(preds, dtype=np.int64).reshape(-1)
    g = np.asarray(groups).reshape(-1)
    if not (y.size == p.size == g.size) or y.size == 0:
        raise ValueError("labels, preds, and groups must share non-zero length")
    per_group: Dict[str, Dict[str, float | None]] = {}
    tprs = []
    fprs = []
    for name in sorted(set(str(item) for item in g)):
        mask = np.array([str(item) == name for item in g], dtype=bool)
        rates = _group_rates(y[mask], p[mask])
        per_group[name] = rates
        if rates["tpr"] is not None:
            tprs.append(rates["tpr"])
        if rates["fpr"] is not None:
            fprs.append(rates["fpr"])
    tpr_gap = round(max(tprs) - min(tprs), 4) if len(tprs) >= 2 else None
    fpr_gap = round(max(fprs) - min(fprs), 4) if len(fprs) >= 2 else None
    eq_odds_diff = max([x for x in (tpr_gap, fpr_gap) if x is not None], default=None)
    return {
        "groups": per_group,
        "tpr_gap": tpr_gap,
        "fpr_gap": fpr_gap,
        "equalized_odds_diff": eq_odds_diff,
    }
