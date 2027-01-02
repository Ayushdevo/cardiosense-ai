"""Pre-computed spatial correlation matrix across multi-lead ECG recordings."""

from __future__ import annotations

from typing import Dict

import numpy as np


def lead_correlation_matrix(leads: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Compute pairwise Pearson correlation across equal-length ECG leads."""
    if len(leads) < 2:
        raise ValueError("Need at least 2 leads for correlation matrix")
    names = list(leads.keys())
    mat = np.vstack([np.asarray(leads[k], dtype=np.float64).reshape(-1) for k in names])
    corr = np.corrcoef(mat)
    corr = np.nan_to_num(corr, nan=0.0)
    return {
        "leads": names,
        "matrix": np.round(corr, 4).tolist(),
    }
