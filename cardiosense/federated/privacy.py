"""Differential Privacy (DP) clipping, Gaussian mechanism, and privacy accountant."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def clip_l2_norm(gradient: np.ndarray, max_norm: float) -> np.ndarray:
    """Clip vector/tensor L2 norm to at most max_norm."""
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive")
    g = np.asarray(gradient, dtype=np.float64)
    norm = float(np.linalg.norm(g))
    if norm <= max_norm:
        return g.copy()
    return g * (max_norm / norm)


def add_dp_gaussian_noise(
    gradient: np.ndarray,
    *,
    max_norm: float = 1.0,
    noise_multiplier: float = 1.1,
    seed: int | None = None,
) -> np.ndarray:
    """Clip gradient and add calibrated isotropic Gaussian DP noise."""
    if noise_multiplier < 0.0:
        raise ValueError("noise_multiplier must be non-negative")
    clipped = clip_l2_norm(gradient, max_norm)
    if noise_multiplier == 0.0:
        return clipped
    rng = np.random.default_rng(seed)
    sigma = noise_multiplier * max_norm
    return clipped + rng.normal(0.0, sigma, size=clipped.shape)


@dataclass
class PrivacyAccountant:
    """Basic Gaussian mechanism privacy-budget tracker (approximate epsilon-delta bound)."""

    delta: float = 1e-5
    epsilon_spent: float = 0.0
    steps: int = 0

    def step(self, *, noise_multiplier: float, sample_rate: float = 1.0) -> float:
        if noise_multiplier <= 0.0 or not (0.0 < sample_rate <= 1.0):
            raise ValueError("Invalid noise_multiplier or sample_rate")
        # Conservative single-step Gaussian DP estimate scaled by sampling rate.
        step_eps = sample_rate * math.sqrt(2.0 * math.log(1.25 / self.delta)) / noise_multiplier
        self.epsilon_spent += step_eps
        self.steps += 1
        return round(self.epsilon_spent, 4)
