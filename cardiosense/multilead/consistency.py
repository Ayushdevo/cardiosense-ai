"""Einthoven triangle and Goldberger consistency checks to detect misplaced leads."""

from __future__ import annotations

from typing import Dict

import numpy as np


def check_einthoven_consistency(
    leads: Dict[str, np.ndarray],
    *,
    tolerance: float = 0.05,
) -> Dict[str, object]:
    """Verify Einthoven's law (I + III == II) and aVR + aVL + aVF == 0."""
    required = ("I", "II", "III")
    if not all(k in leads for k in required):
        return {"checked": False, "reason": "Requires leads I, II, and III"}
    l1 = np.asarray(leads["I"], dtype=np.float64)
    l2 = np.asarray(leads["II"], dtype=np.float64)
    l3 = np.asarray(leads["III"], dtype=np.float64)
    scale = max(float(np.std(l2)), 1e-6)
    residual = float(np.sqrt(np.mean(((l1 + l3) - l2) ** 2))) / scale
    result: Dict[str, object] = {
        "checked": True,
        "einthoven_nrmse": round(residual, 5),
        "einthoven_consistent": bool(residual <= tolerance),
    }
    if all(k in leads for k in ("aVR", "aVL", "aVF")):
        aug_sum = leads["aVR"] + leads["aVL"] + leads["aVF"]
        aug_nrmse = float(np.sqrt(np.mean(aug_sum ** 2))) / scale
        result["goldberger_nrmse"] = round(aug_nrmse, 5)
        result["goldberger_consistent"] = bool(aug_nrmse <= tolerance)
    return result
