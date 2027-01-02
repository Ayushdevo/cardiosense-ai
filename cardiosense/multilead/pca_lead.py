"""SVD/PCA dimensionality reduction for multi-lead ECG eigen-leads."""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_eigen_leads(multilead_matrix: np.ndarray, *, n_components: int = 3) -> Dict[str, object]:
    """Decompose (n_leads, n_samples) ECG into orthogonal eigen-leads via SVD."""
    x = np.asarray(multilead_matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("multilead_matrix must be 2D with at least 2 leads")
    centered = x - np.mean(x, axis=1, keepdims=True)
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    k = max(1, min(int(n_components), s.size))
    energy = s ** 2
    total = max(float(np.sum(energy)), 1e-12)
    explained = [round(float(e / total), 4) for e in energy[:k]]
    return {
        "eigen_leads": (s[:k, None] * vt[:k]),
        "loadings": u[:, :k],
        "explained_variance_ratio": explained,
        "cumulative_variance": round(float(sum(explained)), 4),
    }
