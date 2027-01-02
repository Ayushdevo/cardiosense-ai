"""Frontal-plane mean QRS electrical axis estimation from Leads I and aVF."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np


def estimate_electrical_axis(lead_i: np.ndarray, lead_avf: np.ndarray) -> Dict[str, object]:
    """Estimate frontal-plane mean electrical axis angle in degrees [-180, 180]."""
    l1 = np.asarray(lead_i, dtype=np.float64).reshape(-1)
    avf = np.asarray(lead_avf, dtype=np.float64).reshape(-1)
    if l1.shape != avf.shape or l1.size == 0:
        raise ValueError("lead_i and lead_avf must share non-zero 1D length")
    net_i = float(np.sum(l1))
    net_avf = float(np.sum(avf))
    if abs(net_i) < 1e-12 and abs(net_avf) < 1e-12:
        return {"angle_deg": None, "classification": "indeterminate"}
    angle = math.degrees(math.atan2(net_avf, net_i))
    if -30.0 <= angle <= 90.0:
        cls = "normal_axis"
    elif -90.0 <= angle < -30.0:
        cls = "left_axis_deviation"
    elif 90.0 < angle <= 180.0:
        cls = "right_axis_deviation"
    else:
        cls = "extreme_axis_deviation"
    return {
        "angle_deg": round(angle, 2),
        "classification": cls,
    }
