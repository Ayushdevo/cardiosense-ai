"""Nonlinear HRV descriptors: Poincare plot geometry and Sample Entropy."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np


def poincare_descriptors(rr_ms: np.ndarray) -> Dict[str, float | None]:
    """Compute SD1, SD2, SD1/SD2 ratio, and ellipse area from RR(n) vs RR(n+1)."""
    rr = np.asarray(rr_ms, dtype=np.float64).reshape(-1)
    rr = rr[np.isfinite(rr) & (rr > 0.0)]
    if rr.size < 3:
        return {
            "sd1_ms": None,
            "sd2_ms": None,
            "sd1_sd2_ratio": None,
            "ellipse_area_ms2": None,
        }
    diff = np.diff(rr)
    sd1 = float(np.sqrt(0.5 * np.var(diff, ddof=1)))
    sdnn_sq = float(np.var(rr, ddof=1))
    sd2_sq = max(0.0, 2.0 * sdnn_sq - 0.5 * float(np.var(diff, ddof=1)))
    sd2 = float(np.sqrt(sd2_sq))
    return {
        "sd1_ms": round(sd1, 2),
        "sd2_ms": round(sd2, 2),
        "sd1_sd2_ratio": round(sd1 / sd2, 4) if sd2 > 1e-12 else None,
        "ellipse_area_ms2": round(math.pi * sd1 * sd2, 2),
    }


def sample_entropy(
    series: np.ndarray,
    *,
    m: int = 2,
    r_ratio: float = 0.2,
    max_len: int = 300,
) -> float | None:
    """Estimate Sample Entropy (SampEn) using Chebyshev distance."""
    x = np.asarray(series, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size > max_len:
        x = x[:max_len]
    if x.size < m + 3:
        return None
    std = float(np.std(x))
    if std == 0.0:
        return 0.0
    tol = r_ratio * std

    def _count_matches(order: int) -> int:
        n_vec = x.size - order
        templates = np.lib.stride_tricks.sliding_window_view(x, order)[:n_vec]
        count = 0
        for i in range(n_vec - 1):
            dists = np.max(np.abs(templates[i + 1 :] - templates[i]), axis=1)
            count += int(np.count_nonzero(dists <= tol))
        return count

    b_count = _count_matches(m)
    a_count = _count_matches(m + 1)
    if b_count == 0 or a_count == 0:
        return None
    return round(float(-math.log(a_count / b_count)), 4)


def nonlinear_hrv(rr_ms: np.ndarray) -> Dict[str, float | None]:
    """Return combined nonlinear HRV summary dictionary."""
    out = poincare_descriptors(rr_ms)
    out["sample_entropy"] = sample_entropy(rr_ms)
    return out
