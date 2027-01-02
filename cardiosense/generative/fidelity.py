"""Synthetic biosignal fidelity and memorization-risk checks (MMD & NN distance)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def rbf_mmd_squared(real: np.ndarray, synthetic: np.ndarray, *, gamma: float = 1.0) -> float:
    """Compute biased RBF-kernel Maximum Mean Discrepancy (MMD^2) between batches."""
    x = np.asarray(real, dtype=np.float64)
    y = np.asarray(synthetic, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]

    def _k(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        sq = np.sum(a ** 2, axis=1, keepdims=True) + np.sum(b ** 2, axis=1) - 2.0 * (a @ b.T)
        return np.exp(-gamma * np.maximum(sq, 0.0))

    return float(max(0.0, np.mean(_k(x, x)) + np.mean(_k(y, y)) - 2.0 * np.mean(_k(x, y))))


def synthetic_privacy_check(real: np.ndarray, synthetic: np.ndarray) -> Dict[str, float]:
    """Check nearest-neighbor L2 distance to flag potential memorization of training signals."""
    r = np.asarray(real, dtype=np.float64)
    s = np.asarray(synthetic, dtype=np.float64)
    if r.ndim != 2 or s.ndim != 2 or r.shape[1] != s.shape[1]:
        raise ValueError("real and synthetic must be 2D with matching feature dimension")
    min_dists = []
    for row in s:
        dists = np.linalg.norm(r - row[None, :], axis=1)
        min_dists.append(float(np.min(dists)))
    arr = np.asarray(min_dists, dtype=np.float64)
    return {
        "mmd_squared": round(rbf_mmd_squared(r, s, gamma=1.0 / max(r.shape[1], 1)), 5),
        "min_nn_distance": round(float(np.min(arr)), 4),
        "median_nn_distance": round(float(np.median(arr)), 4),
        "exact_copy_fraction": round(float(np.mean(arr < 1e-6)), 4),
    }
