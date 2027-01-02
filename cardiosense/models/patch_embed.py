"""1D ECG patch tokenization and Rotary Positional Embedding (RoPE)."""

from __future__ import annotations

import numpy as np


class PatchEmbedding1D:
    """Slice a 1D waveform (L, C) into non-overlapping patches projected to d_model."""

    def __init__(
        self,
        patch_size: int = 16,
        in_channels: int = 1,
        d_model: int = 32,
        seed: int = 7,
    ) -> None:
        if patch_size < 1 or in_channels < 1 or d_model < 2:
            raise ValueError("Invalid patch embedding dimensions")
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.d_model = d_model
        rng = np.random.default_rng(seed)
        fan_in = patch_size * in_channels
        self.proj = rng.normal(0.0, 1.0 / np.sqrt(fan_in), size=(fan_in, d_model))
        self.bias = np.zeros(d_model, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[1] != self.in_channels:
            raise ValueError(f"Expected (seq_len, {self.in_channels}), got {arr.shape}")
        n_patches = arr.shape[0] // self.patch_size
        if n_patches == 0:
            raise ValueError(f"Sequence length {arr.shape[0]} shorter than patch_size {self.patch_size}")
        trimmed = arr[: n_patches * self.patch_size]
        patches = trimmed.reshape(n_patches, self.patch_size * self.in_channels)
        return patches @ self.proj + self.bias


def apply_rope_1d(x: np.ndarray, *, base: float = 10000.0) -> np.ndarray:
    """Apply Rotary Positional Embedding (RoPE) to token tensor (seq_len, d_model)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] % 2 != 0:
        raise ValueError("RoPE requires 2D input (seq_len, d_model) with even d_model")
    seq_len, d_model = arr.shape
    half = d_model // 2
    positions = np.arange(seq_len, dtype=np.float64)[:, None]
    inv_freq = 1.0 / (base ** (np.arange(0, d_model, 2, dtype=np.float64) / d_model))
    angles = positions * inv_freq[None, :]
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    x_even = arr[:, 0::2]
    x_odd = arr[:, 1::2]
    rotated = np.empty_like(arr)
    rotated[:, 0::2] = x_even * cos_a - x_odd * sin_a
    rotated[:, 1::2] = x_even * sin_a + x_odd * cos_a
    _ = half
    return rotated
