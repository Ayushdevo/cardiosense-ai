"""Magnitude pruning and knowledge distillation loss helpers for model compression."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def magnitude_prune(weights: np.ndarray, sparsity: float) -> Tuple[np.ndarray, np.ndarray]:
    """Zero out lowest-magnitude weights to hit target sparsity in [0, 1)."""
    if not (0.0 <= sparsity < 1.0):
        raise ValueError("sparsity must satisfy 0 <= sparsity < 1")
    w = np.asarray(weights, dtype=np.float64).copy()
    if w.size == 0 or sparsity == 0.0:
        return w, np.ones_like(w, dtype=bool)
    threshold = float(np.quantile(np.abs(w), sparsity))
    mask = np.abs(w) >= threshold
    w[~mask] = 0.0
    return w, mask


def sparsity_report(weights: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(weights, dtype=np.float64)
    total = arr.size
    zeros = int(np.count_nonzero(arr == 0.0))
    return {
        "total_params": float(total),
        "nonzero_params": float(total - zeros),
        "sparsity": round(zeros / max(total, 1), 4),
    }


def distillation_loss_binary(
    student_prob: float,
    teacher_prob: float,
    hard_label: int,
    *,
    temperature: float = 2.0,
    alpha: float = 0.5,
) -> float:
    """Combine soft teacher KL divergence with hard binary cross-entropy loss."""
    if temperature <= 0.0 or not (0.0 <= alpha <= 1.0):
        raise ValueError("Invalid temperature or alpha")
    eps = 1e-7
    ps = min(max(float(student_prob), eps), 1.0 - eps)
    pt = min(max(float(teacher_prob), eps), 1.0 - eps)
    y = float(hard_label)
    ce = -(y * np.log(ps) + (1.0 - y) * np.log(1.0 - ps))

    zs = np.log(ps / (1.0 - ps)) / temperature
    zt = np.log(pt / (1.0 - pt)) / temperature
    soft_s = 1.0 / (1.0 + np.exp(-zs))
    soft_t = 1.0 / (1.0 + np.exp(-zt))
    kl = soft_t * np.log(soft_t / soft_s) + (1.0 - soft_t) * np.log((1.0 - soft_t) / (1.0 - soft_s))
    return float((1.0 - alpha) * ce + alpha * (temperature ** 2) * kl)
