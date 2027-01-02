"""Pure-NumPy reference Selective State-Space Model (SSM / Mamba-style) block for 1D ECG.

Demonstrates linear O(N) recurrent sequence modeling with input-dependent
discretization (Delta, B, C) and bidirectional scanning inspired by ECG-Mamba.
Reference educational implementation (untrained random weights).
"""

from __future__ import annotations

import numpy as np


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class SelectiveSSMBlock:
    """Input-selective diagonal State-Space scan operating in O(L * D * S) time."""

    def __init__(self, d_model: int = 16, d_state: int = 8, seed: int = 42) -> None:
        if d_model < 1 or d_state < 1:
            raise ValueError("d_model and d_state must be positive integers")
        self.d_model = d_model
        self.d_state = d_state
        rng = np.random.default_rng(seed)
        # Initialize log(-A) so continuous state matrix A is strictly negative (stable).
        self.a_log = np.log(np.arange(1, d_state + 1, dtype=np.float64))[None, :]
        self.a_log = np.repeat(self.a_log, d_model, axis=0)
        scale = 1.0 / np.sqrt(d_model)
        self.w_dt = rng.normal(0.0, scale, size=(d_model, d_model))
        self.b_dt = np.full(d_model, -1.0, dtype=np.float64)
        self.w_b = rng.normal(0.0, scale, size=(d_model, d_state))
        self.w_c = rng.normal(0.0, scale, size=(d_model, d_state))
        self.d_skip = np.ones(d_model, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Process sequence shaped (seq_len, d_model) and return same shape."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.d_model:
            raise ValueError(f"Expected input shape (seq_len, {self.d_model}), got {arr.shape}")
        seq_len = arr.shape[0]
        a = -np.exp(self.a_log)  # (d_model, d_state)
        h = np.zeros((self.d_model, self.d_state), dtype=np.float64)
        out = np.zeros_like(arr)
        for t in range(seq_len):
            xt = arr[t]
            dt = _softplus(xt @ self.w_dt + self.b_dt)  # (d_model,)
            b_t = xt @ self.w_b  # (d_state,)
            c_t = xt @ self.w_c  # (d_state,)
            a_bar = np.exp(np.clip(dt[:, None] * a, -20.0, 0.0))
            b_bar = dt[:, None] * b_t[None, :]
            h = a_bar * h + b_bar * xt[:, None]
            out[t] = (h @ c_t) + self.d_skip * xt
        return _silu(out)


class BidirectionalSSMBlock:
    """Bidirectional selective SSM block fusing forward and reverse ECG context."""

    def __init__(self, d_model: int = 16, d_state: int = 8, seed: int = 42) -> None:
        self.fwd = SelectiveSSMBlock(d_model=d_model, d_state=d_state, seed=seed)
        self.bwd = SelectiveSSMBlock(d_model=d_model, d_state=d_state, seed=seed + 1)

    def forward(self, x: np.ndarray) -> np.ndarray:
        y_fwd = self.fwd.forward(x)
        y_bwd = self.bwd.forward(x[::-1])[::-1]
        return 0.5 * (y_fwd + y_bwd)
