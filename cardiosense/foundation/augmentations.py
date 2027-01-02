"""Physiology-aware ECG data augmentations for self-supervised pretraining."""

from __future__ import annotations

import numpy as np


def add_gaussian_noise(x: np.ndarray, std: float = 0.05, *, rng: np.random.Generator | None = None) -> np.ndarray:
    gen = np.random.default_rng() if rng is None else rng
    return np.asarray(x, dtype=np.float64) + gen.normal(0.0, std, size=np.asarray(x).shape)


def add_baseline_wander(
    x: np.ndarray,
    sampling_rate_hz: float,
    *,
    amplitude: float = 0.15,
    freq_hz: float = 0.25,
    phase: float = 0.0,
) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    t = np.arange(arr.shape[0], dtype=np.float64) / sampling_rate_hz
    drift = amplitude * np.sin(2.0 * np.pi * freq_hz * t + phase)
    if arr.ndim == 2:
        drift = drift[:, None]
    return arr + drift


def random_amplitude_scale(
    x: np.ndarray,
    *,
    low: float = 0.8,
    high: float = 1.2,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    gen = np.random.default_rng() if rng is None else rng
    factor = float(gen.uniform(low, high))
    return np.asarray(x, dtype=np.float64) * factor


def random_time_mask(
    x: np.ndarray,
    *,
    max_ratio: float = 0.15,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    gen = np.random.default_rng() if rng is None else rng
    out = np.asarray(x, dtype=np.float64).copy()
    n = out.shape[0]
    width = max(1, int(gen.integers(1, max(2, int(n * max_ratio) + 1))))
    start = int(gen.integers(0, max(1, n - width + 1)))
    out[start : start + width] = 0.0
    return out


def random_lead_dropout(
    multilead: np.ndarray,
    *,
    drop_prob: float = 0.25,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Randomly zero out ECG leads while keeping at least one lead active."""
    gen = np.random.default_rng() if rng is None else rng
    arr = np.asarray(multilead, dtype=np.float64).copy()
    if arr.ndim != 2:
        raise ValueError("multilead must be 2D (n_leads, n_samples)")
    mask = gen.random(arr.shape[0]) >= drop_prob
    if not np.any(mask):
        mask[int(gen.integers(0, arr.shape[0]))] = True
    arr[~mask] = 0.0
    return arr


def polarity_flip(x: np.ndarray) -> np.ndarray:
    return -np.asarray(x, dtype=np.float64)
