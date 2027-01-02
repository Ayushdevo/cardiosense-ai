"""Pure-NumPy ConvNeXt-1D depthwise separable block for modern ECG CNN backbones."""

from __future__ import annotations

import numpy as np


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))


def _layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


class ConvNeXt1DBlock:
    """Large-kernel depthwise Conv1D + LayerNorm + inverted bottleneck MLP + residual."""

    def __init__(self, dim: int = 16, kernel_size: int = 7, expand: int = 2, seed: int = 31) -> None:
        if kernel_size % 2 == 0 or kernel_size < 3:
            raise ValueError("kernel_size must be an odd integer >= 3")
        self.dim = dim
        self.kernel_size = kernel_size
        rng = np.random.default_rng(seed)
        self.dw_kernel = rng.normal(0.0, 1.0 / np.sqrt(kernel_size), size=(kernel_size, dim))
        hidden = dim * expand
        self.pw1 = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, hidden))
        self.pw2 = rng.normal(0.0, 1.0 / np.sqrt(hidden), size=(hidden, dim))

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"Expected shape (seq_len, {self.dim}), got {arr.shape}")
        pad = self.kernel_size // 2
        padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
        dw = np.zeros_like(arr)
        for t in range(arr.shape[0]):
            dw[t] = np.sum(padded[t : t + self.kernel_size] * self.dw_kernel, axis=0)
        h = _layer_norm(dw)
        h = _gelu(h @ self.pw1) @ self.pw2
        return arr + h
