"""Selective prediction / defer-to-clinician abstention policies and risk-coverage curve."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def should_defer(
    prob_abnormal: float,
    *,
    sqi_score: float = 1.0,
    min_sqi: float = 0.50,
    abstain_band: tuple[float, float] = (0.35, 0.65),
    conformal_set_size: int = 1,
    is_ood: bool = False,
) -> Dict[str, object]:
    """Decide whether an automated prediction should be deferred for human review."""
    reasons: List[str] = []
    p = float(prob_abnormal)
    if sqi_score < min_sqi:
        reasons.append(f"Low signal quality score ({sqi_score:.2f} < {min_sqi:.2f})")
    if abstain_band[0] <= p <= abstain_band[1]:
        reasons.append(f"Borderline probability ({p:.3f} inside abstention band {abstain_band})")
    if conformal_set_size != 1:
        reasons.append(f"Conformal prediction set is non-singleton (size={conformal_set_size})")
    if is_ood:
        reasons.append("Recording features flagged as out-of-distribution")
    return {
        "defer": len(reasons) > 0,
        "reasons": reasons,
    }


def risk_coverage_curve(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    n_points: int = 10,
) -> List[Dict[str, float]]:
    """Compute error rate vs coverage as confidence threshold increases."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if p.size != y.size or p.size == 0:
        raise ValueError("probs and labels must have matching non-zero length")
    conf = np.maximum(p, 1.0 - p)
    preds = (p >= 0.5).astype(np.int64)
    correct = (preds == y).astype(np.float64)
    thresholds = np.linspace(0.5, float(np.max(conf)), max(2, int(n_points)))
    curve: List[Dict[str, float]] = []
    for thr in thresholds:
        mask = conf >= thr
        if not np.any(mask):
            continue
        coverage = float(np.mean(mask))
        risk = float(1.0 - np.mean(correct[mask]))
        curve.append(
            {
                "threshold": round(float(thr), 4),
                "coverage": round(coverage, 4),
                "selective_risk": round(risk, 4),
            }
        )
    return curve
