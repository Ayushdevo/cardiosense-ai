"""Monte Carlo Dropout epistemic uncertainty estimation and predictive entropy."""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np


def binary_entropy(prob: float) -> float:
    """Compute Shannon binary entropy in bits (max 1.0 at p=0.5)."""
    p = min(max(float(prob), 1e-12), 1.0 - 1e-12)
    return float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))


def mc_dropout_summary(samples: np.ndarray) -> Dict[str, float]:
    """Summarize stochastic forward passes into epistemic/aleatoric uncertainty metrics."""
    probs = np.clip(np.asarray(samples, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if probs.size == 0:
        raise ValueError("samples must be non-empty")
    mean_p = float(np.mean(probs))
    std_p = float(np.std(probs))
    pred_entropy = binary_entropy(mean_p)
    expected_entropy = float(np.mean([binary_entropy(p) for p in probs]))
    mutual_info = max(0.0, pred_entropy - expected_entropy)
    return {
        "mean_probability": round(mean_p, 5),
        "std_probability": round(std_p, 5),
        "predictive_entropy_bits": round(pred_entropy, 5),
        "expected_entropy_bits": round(expected_entropy, 5),
        "mutual_information_bits": round(mutual_info, 5),
        "n_passes": int(probs.size),
    }


def run_mc_dropout(
    forward_fn: Callable[[np.ndarray], np.ndarray],
    signal_batch: np.ndarray,
    *,
    n_passes: int = 20,
) -> Dict[str, float]:
    """Run n_passes stochastic forward evaluations and return uncertainty summary."""
    if n_passes < 2:
        raise ValueError("n_passes must be at least 2")
    outputs = [float(np.asarray(forward_fn(signal_batch)).reshape(-1)[0]) for _ in range(n_passes)]
    return mc_dropout_summary(np.asarray(outputs, dtype=np.float64))
