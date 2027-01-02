"""Heuristic rhythm screening flags derived from RR interval sequences."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def screen_rhythm_flags(rr_ms: np.ndarray) -> Dict[str, object]:
    """Emit non-diagnostic educational rhythm screening cues from RR intervals."""
    rr = np.asarray(rr_ms, dtype=np.float64).reshape(-1)
    rr = rr[np.isfinite(rr) & (rr > 0.0)]
    if rr.size < 2:
        return {"flags": [], "mean_hr_bpm": None, "rr_cv": None, "irregularity_ratio": None}
    mean_rr = float(np.mean(rr))
    mean_hr = 60000.0 / mean_rr
    rr_cv = float(np.std(rr, ddof=1) / mean_rr)
    diff_ratio = float(np.mean(np.abs(np.diff(rr)) / mean_rr))
    flags: List[str] = []
    if mean_hr < 60.0:
        flags.append("bradycardia_range_hr")
    elif mean_hr > 100.0:
        flags.append("tachycardia_range_hr")
    if rr_cv > 0.12 or diff_ratio > 0.15:
        flags.append("irregular_rr_spacing")
    return {
        "flags": flags,
        "mean_hr_bpm": round(mean_hr, 2),
        "rr_cv": round(rr_cv, 4),
        "irregularity_ratio": round(diff_ratio, 4),
    }
