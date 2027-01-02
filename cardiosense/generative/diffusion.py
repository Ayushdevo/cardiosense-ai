"""1D DDPM forward diffusion schedule and deterministic DDIM reverse step."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def cosine_beta_schedule(timesteps: int = 100, *, s: float = 0.008) -> Dict[str, np.ndarray]:
    """Nichol & Dhariwal cosine noise schedule returning betas, alphas, alpha_bar."""
    if timesteps < 2:
        raise ValueError("timesteps must be >= 2")
    steps = np.linspace(0.0, float(timesteps), timesteps + 1) / float(timesteps)
    f_t = np.cos(((steps + s) / (1.0 + s)) * (0.5 * np.pi)) ** 2
    alpha_bar = f_t / f_t[0]
    betas = np.clip(1.0 - (alpha_bar[1:] / alpha_bar[:-1]), 1e-5, 0.999)
    alphas = 1.0 - betas
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bar": np.cumprod(alphas),
    }


def forward_diffuse(
    x0: np.ndarray,
    alpha_bar_t: float,
    *,
    noise: np.ndarray | None = None,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample x_t = sqrt(a_bar) x_0 + sqrt(1 - a_bar) eps."""
    clean = np.asarray(x0, dtype=np.float64)
    eps = np.random.default_rng(seed).normal(size=clean.shape) if noise is None else np.asarray(noise, dtype=np.float64)
    a_bar = min(max(float(alpha_bar_t), 1e-6), 1.0 - 1e-6)
    x_t = np.sqrt(a_bar) * clean + np.sqrt(1.0 - a_bar) * eps
    return x_t, eps


def ddim_reverse_step(
    x_t: np.ndarray,
    eps_pred: np.ndarray,
    alpha_bar_t: float,
    alpha_bar_prev: float,
) -> np.ndarray:
    """Deterministic DDIM update (eta=0) predicting x_{t-1} from x_t and eps_theta."""
    a_t = min(max(float(alpha_bar_t), 1e-6), 1.0 - 1e-6)
    a_prev = min(max(float(alpha_bar_prev), 1e-6), 1.0)
    x0_hat = (x_t - np.sqrt(1.0 - a_t) * eps_pred) / np.sqrt(a_t)
    dir_xt = np.sqrt(max(0.0, 1.0 - a_prev)) * eps_pred
    return np.sqrt(a_prev) * x0_hat + dir_xt
