"""Distribution drift detection using PSI and two-sample Kolmogorov-Smirnov test."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import ks_2samp


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cur = np.asarray(current, dtype=np.float64).reshape(-1)
    if ref.size < 2 or cur.size < 2:
        raise ValueError("reference and current must each contain at least 2 values")
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)))
    if edges.size < 2:
        return 0.0
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.maximum(ref_counts / ref.size, eps)
    cur_pct = np.maximum(cur_counts / cur.size, eps)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_distribution_drift(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
    ks_alpha: float = 0.05,
) -> Dict[str, object]:
    """Assess data drift with both PSI and two-sample KS statistic."""
    psi = population_stability_index(reference, current)
    ks_res = ks_2samp(reference, current)
    if psi >= psi_alert:
        severity = "alert"
    elif psi >= psi_warn or float(ks_res.pvalue) < ks_alpha:
        severity = "warning"
    else:
        severity = "stable"
    return {
        "psi": round(psi, 5),
        "ks_statistic": round(float(ks_res.statistic), 5),
        "ks_pvalue": round(float(ks_res.pvalue), 5),
        "severity": severity,
    }
