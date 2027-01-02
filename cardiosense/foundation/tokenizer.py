"""Symbolic quantile tokenizer turning 1D ECG waveforms into discrete tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class QuantileECGTokenizer:
    """Fit empirical amplitude bin edges and encode ECG signals as discrete token IDs."""

    vocab_size: int = 64
    edges: np.ndarray | None = None

    def fit(self, signal: np.ndarray) -> "QuantileECGTokenizer":
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        x = np.asarray(signal, dtype=np.float64).reshape(-1)
        qs = np.linspace(0.0, 1.0, self.vocab_size + 1)
        self.edges = np.quantile(x, qs)
        return self

    def encode(self, signal: np.ndarray) -> List[int]:
        if self.edges is None:
            raise RuntimeError("Tokenizer must be fit before encoding")
        x = np.asarray(signal, dtype=np.float64).reshape(-1)
        inner = self.edges[1:-1]
        ids = np.digitize(x, inner, right=False)
        return np.clip(ids, 0, self.vocab_size - 1).astype(int).tolist()

    def decode(self, token_ids: List[int]) -> np.ndarray:
        if self.edges is None:
            raise RuntimeError("Tokenizer must be fit before decoding")
        centers = 0.5 * (self.edges[:-1] + self.edges[1:])
        idx = np.clip(np.asarray(token_ids, dtype=int), 0, self.vocab_size - 1)
        return centers[idx]
