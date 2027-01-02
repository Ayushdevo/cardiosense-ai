"""Standard 12-lead ECG schema and Einthoven / Goldberger lead derivations."""

from __future__ import annotations

from typing import Dict

import numpy as np

STANDARD_12_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def derive_limb_leads(lead_i: np.ndarray, lead_ii: np.ndarray) -> Dict[str, np.ndarray]:
    """Derive III, aVR, aVL, and aVF mathematically from leads I and II."""
    l1 = np.asarray(lead_i, dtype=np.float64).reshape(-1)
    l2 = np.asarray(lead_ii, dtype=np.float64).reshape(-1)
    if l1.shape != l2.shape or l1.size == 0:
        raise ValueError("lead_i and lead_ii must share non-zero 1D length")
    l3 = l2 - l1
    avr = -0.5 * (l1 + l2)
    avl = l1 - 0.5 * l2
    avf = l2 - 0.5 * l1
    return {
        "I": l1.copy(),
        "II": l2.copy(),
        "III": l3,
        "aVR": avr,
        "aVL": avl,
        "aVF": avf,
    }


def expand_to_6_limb_leads(leads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Return copy of lead dict augmented with derived limb leads when I & II exist."""
    out = {k: np.asarray(v, dtype=np.float64).copy() for k, v in leads.items()}
    if "I" in out and "II" in out:
        derived = derive_limb_leads(out["I"], out["II"])
        for name, values in derived.items():
            out.setdefault(name, values)
    return out
