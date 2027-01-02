"""Cross-lead spatial attention pooling for multi-lead ECG representations."""

from __future__ import annotations

from typing import Tuple

import numpy as np


class CrossLeadAttentionPool:
    """Compute learnable-style importance weights across leads (n_leads, n_features)."""

    def __init__(self, n_features: int, seed: int = 17) -> None:
        rng = np.random.default_rng(seed)
        self.query = rng.normal(0.0, 1.0 / np.sqrt(n_features), size=(n_features,))

    def forward(self, lead_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (pooled_vector, lead_attention_weights)."""
        x = np.asarray(lead_features, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("lead_features must be 2D (n_leads, n_features)")
        scores = x @ self.query
        shifted = scores - np.max(scores)
        weights = np.exp(shifted)
        weights /= np.sum(weights)
        pooled = weights @ x
        return pooled, weights
