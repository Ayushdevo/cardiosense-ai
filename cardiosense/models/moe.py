"""Sparse Top-K Mixture-of-Experts (MoE) layer with load-balancing auxiliary loss."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


class SparseMoE1D:
    """Token-wise sparse Top-K Mixture-of-Experts block for rhythm specialization."""

    def __init__(
        self,
        d_model: int = 16,
        n_experts: int = 4,
        top_k: int = 2,
        seed: int = 23,
    ) -> None:
        if top_k < 1 or top_k > n_experts:
            raise ValueError("top_k must satisfy 1 <= top_k <= n_experts")
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.router = rng.normal(0.0, scale, size=(d_model, n_experts))
        self.experts = [rng.normal(0.0, scale, size=(d_model, d_model)) for _ in range(n_experts)]

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (output_tokens, load_balance_loss) for input (seq_len, d_model)."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.d_model:
            raise ValueError(f"Expected shape (seq_len, {self.d_model}), got {arr.shape}")
        probs = _softmax(arr @ self.router)  # (L, E)
        out = np.zeros_like(arr)
        counts = np.zeros(self.n_experts, dtype=np.float64)
        for i in range(arr.shape[0]):
            top_idx = np.argsort(-probs[i])[: self.top_k]
            weights = probs[i, top_idx]
            weights = weights / np.sum(weights)
            token_out = np.zeros(self.d_model, dtype=np.float64)
            for idx, w in zip(top_idx, weights):
                counts[idx] += 1.0
                token_out += w * np.tanh(arr[i] @ self.experts[int(idx)])
            out[i] = token_out
        f_i = counts / max(float(arr.shape[0] * self.top_k), 1.0)
        p_i = np.mean(probs, axis=0)
        aux_loss = float(self.n_experts * np.sum(f_i * p_i))
        return out, aux_loss
