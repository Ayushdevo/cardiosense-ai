"""Mamba-2 Structured State-Space Duality (SSD) reference block (chunked matrix form).

Implements the core mathematical duality connecting scalar-decay causal SSMs with
structured semiseparable linear attention: Y = (L * (C B^T)) X.
Untrained educational reference in pure NumPy.
"""

from __future__ import annotations

import numpy as np


def ssd_causal_mask(seq_len: int, decay_rates: np.ndarray) -> np.ndarray:
    """Build lower-triangular semiseparable decay matrix L[i, j] = prod_{k=j+1..i} exp(a_k)."""
    a = np.asarray(decay_rates, dtype=np.float64).reshape(seq_len)
    cumsum = np.cumsum(np.clip(a, -5.0, 0.0))
    diff = cumsum[:, None] - cumsum[None, :]
    lower = np.tril(np.ones((seq_len, seq_len), dtype=bool))
    return np.where(lower, np.exp(np.clip(diff, -40.0, 0.0)), 0.0)


class Mamba2SSDBlock:
    """Minimal multi-head Structured State-Space Duality (SSD) block for 1D ECG tokens."""

    def __init__(self, d_model: int = 16, n_heads: int = 4, d_state: int = 8, seed: int = 51) -> None:
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_state = d_state
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.w_x = rng.normal(0.0, scale, size=(d_model, d_model))
        self.w_b = rng.normal(0.0, scale, size=(d_model, n_heads * d_state))
        self.w_c = rng.normal(0.0, scale, size=(d_model, n_heads * d_state))
        self.w_a = rng.normal(0.0, scale, size=(d_model, n_heads))
        self.w_out = rng.normal(0.0, scale, size=(d_model, d_model))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute structured linear-attention duality over (seq_len, d_model)."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.d_model:
            raise ValueError(f"Expected shape (seq_len, {self.d_model}), got {arr.shape}")
        seq_len = arr.shape[0]
        v = (arr @ self.w_x).reshape(seq_len, self.n_heads, self.head_dim)
        b = (arr @ self.w_b).reshape(seq_len, self.n_heads, self.d_state)
        c = (arr @ self.w_c).reshape(seq_len, self.n_heads, self.d_state)
        # Strictly negative log-decay per head and step (stable forgetting).
        a = -np.log1p(np.exp(np.clip(arr @ self.w_a, -10.0, 5.0)))  # (L, H)
        heads = []
        for h in range(self.n_heads):
            l_mat = ssd_causal_mask(seq_len, a[:, h])
            cb_gram = c[:, h, :] @ b[:, h, :].T
            attn = l_mat * cb_gram
            heads.append(attn @ v[:, h, :])
        concat = np.concatenate(heads, axis=-1)
        return arr + (concat @ self.w_out)
