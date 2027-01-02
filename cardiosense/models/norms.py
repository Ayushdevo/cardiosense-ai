"""RMSNorm and SwiGLU activation primitives used in modern 1D foundation backbones."""

from __future__ import annotations

import numpy as np


def rms_norm(x: np.ndarray, *, gamma: np.ndarray | None = None, eps: float = 1e-6) -> np.ndarray:
    """Apply Root Mean Square Layer Normalization along the last axis."""
    arr = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(arr ** 2, axis=-1, keepdims=True) + eps)
    normed = arr / rms
    if gamma is not None:
        return normed * np.asarray(gamma, dtype=np.float64)
    return normed


def swiglu(x: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray) -> np.ndarray:
    """Apply SwiGLU gated linear unit: SiLU(x @ W_gate) * (x @ W_up)."""
    gate = x @ w_gate
    silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -40.0, 40.0)))
    return silu_gate * (x @ w_up)
