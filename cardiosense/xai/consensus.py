"""Agreement metrics comparing multiple ECG explainability attribution methods."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import spearmanr


def attribution_consensus(attr_a: np.ndarray, attr_b: np.ndarray) -> Dict[str, float]:
    """Compute Spearman rank correlation and top-20% overlap between two saliency maps."""
    a = np.abs(np.asarray(attr_a, dtype=np.float64).reshape(-1))
    b = np.abs(np.asarray(attr_b, dtype=np.float64).reshape(-1))
    if a.shape != b.shape or a.size < 4:
        raise ValueError("Attributions must share length >= 4")
    rho_res = spearmanr(a, b)
    rho = 0.0 if np.isnan(rho_res.correlation) else float(rho_res.correlation)
    k = max(1, int(round(0.2 * a.size)))
    top_a = set(np.argsort(-a)[:k].tolist())
    top_b = set(np.argsort(-b)[:k].tolist())
    jaccard = len(top_a & top_b) / max(len(top_a | top_b), 1)
    return {
        "spearman_rho": round(rho, 4),
        "top20_jaccard": round(float(jaccard), 4),
    }
