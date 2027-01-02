"""Model-agnostic saliency stability check under small Gaussian input perturbations."""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from scipy.stats import spearmanr


def attribution_stability(
    explain_fn: Callable[[np.ndarray], np.ndarray],
    signal_window: np.ndarray,
    *,
    noise_std: float = 0.02,
    n_trials: int = 3,
    seed: int = 0,
) -> Dict[str, float]:
    """Measure average rank stability between clean and perturbed explanations."""
    rng = np.random.default_rng(seed)
    x = np.asarray(signal_window, dtype=np.float64).reshape(-1)
    base = np.abs(np.asarray(explain_fn(x), dtype=np.float64).reshape(-1))
    rhos = []
    for _ in range(max(1, int(n_trials))):
        pert = x + rng.normal(0.0, noise_std, size=x.shape)
        alt = np.abs(np.asarray(explain_fn(pert), dtype=np.float64).reshape(-1))
        rho = float(spearmanr(base, alt).correlation)
        if np.isfinite(rho):
            rhos.append(rho)
    mean_rho = float(np.mean(rhos)) if rhos else 0.0
    return {"mean_spearman_stability": round(mean_rho, 4), "n_trials": int(n_trials)}
