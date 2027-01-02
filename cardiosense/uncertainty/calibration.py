"""Probability calibration: temperature scaling, ECE, MCE, and Brier score."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.optimize import minimize_scalar


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute binary Brier score (mean squared probability error)."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p.size != y.size or p.size == 0:
        raise ValueError("probs and labels must have matching non-zero length")
    return float(np.mean((p - y) ** 2))


def calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = 10,
) -> Dict[str, object]:
    """Compute Expected Calibration Error (ECE), MCE, Brier score, and reliability bins."""
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p.size != y.size or p.size == 0:
        raise ValueError("probs and labels must have matching non-zero length")
    edges = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    ece = 0.0
    mce = 0.0
    bins: List[Dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        gap = abs(acc - conf)
        ece += (count / p.size) * gap
        mce = max(mce, gap)
        bins.append(
            {
                "bin_low": round(float(lo), 3),
                "bin_high": round(float(hi), 3),
                "count": count,
                "mean_confidence": round(conf, 4),
                "empirical_rate": round(acc, 4),
                "gap": round(gap, 4),
            }
        )
    return {
        "ece": round(float(ece), 5),
        "mce": round(float(mce), 5),
        "brier_score": round(brier_score(p, y), 5),
        "bins": bins,
    }


def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit positive scalar temperature T minimizing binary negative log-likelihood."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if z.size != y.size or z.size == 0:
        raise ValueError("logits and labels must have matching non-zero length")

    def nll(temp: float) -> float:
        p = np.clip(_sigmoid(z / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def apply_temperature_scaling(prob_or_logit: float, temperature: float, *, is_logit: bool = False) -> float:
    """Apply fitted temperature T to a binary probability or logit."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if is_logit:
        logit = float(prob_or_logit)
    else:
        p = min(max(float(prob_or_logit), 1e-7), 1.0 - 1e-7)
        logit = float(np.log(p / (1.0 - p)))
    return float(_sigmoid(np.asarray(logit / temperature)))
