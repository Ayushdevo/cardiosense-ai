"""Pairwise zero-sum additive masking concept demo for federated secure aggregation."""

from __future__ import annotations

from typing import List

import numpy as np


def secure_aggregate_masked(client_vectors: List[np.ndarray], *, seed: int = 0) -> np.ndarray:
    """Demonstrate Bonawitz-style pairwise masks that cancel exactly when summed."""
    if len(client_vectors) < 2:
        raise ValueError("Secure aggregation requires at least 2 clients")
    vecs = [np.asarray(v, dtype=np.float64) for v in client_vectors]
    shape = vecs[0].shape
    if any(v.shape != shape for v in vecs):
        raise ValueError("All client vectors must share identical shape")
    rng = np.random.default_rng(seed)
    masked = [v.copy() for v in vecs]
    n = len(vecs)
    for i in range(n):
        for j in range(i + 1, n):
            mask = rng.normal(0.0, 10.0, size=shape)
            masked[i] += mask
            masked[j] -= mask
    return np.sum(masked, axis=0) / float(n)
