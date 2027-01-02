"""Perturbation-based faithfulness metrics (deletion / insertion AUC) for XAI."""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np


PredictFn = Callable[[np.ndarray], np.ndarray]


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def _prob(predict_fn: PredictFn, batch: np.ndarray) -> np.ndarray:
    return np.asarray(predict_fn(batch), dtype=np.float64).reshape(batch.shape[0], -1)[:, 0]


def deletion_insertion_auc(
    predict_fn: PredictFn,
    signal_window: np.ndarray,
    attribution: np.ndarray,
    *,
    steps: int = 10,
    baseline_value: float = 0.0,
) -> Dict[str, float]:
    """Compute deletion AUC (lower=better) and insertion AUC (higher=better)."""
    x = np.asarray(signal_window, dtype=np.float64).reshape(-1)
    attr = np.abs(np.asarray(attribution, dtype=np.float64).reshape(-1))
    if x.size != attr.size or x.size < 2:
        raise ValueError("signal_window and attribution must share length >= 2")
    n_steps = max(2, min(int(steps), x.size))
    order = np.argsort(-attr)
    fractions = np.linspace(0.0, 1.0, n_steps)

    del_batch: List[np.ndarray] = []
    ins_batch: List[np.ndarray] = []
    for frac in fractions:
        k = int(round(frac * x.size))
        d = x.copy()
        ins = np.full_like(x, baseline_value)
        if k > 0:
            idx = order[:k]
            d[idx] = baseline_value
            ins[idx] = x[idx]
        del_batch.append(d.reshape(x.size, 1))
        ins_batch.append(ins.reshape(x.size, 1))

    del_scores = _prob(predict_fn, np.stack(del_batch, axis=0))
    ins_scores = _prob(predict_fn, np.stack(ins_batch, axis=0))
    return {
        "deletion_auc": round(_trapz(del_scores, fractions), 4),
        "insertion_auc": round(_trapz(ins_scores, fractions), 4),
        "score_drop_full": round(float(del_scores[0] - del_scores[-1]), 4),
    }
