"""Federated Averaging (FedAvg) and FedProx aggregation primitives for hospital silos."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def fedavg_aggregate(
    client_updates: Sequence[np.ndarray],
    client_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute sample-weighted average of client parameter vectors/tensors."""
    if not client_updates:
        raise ValueError("client_updates must be non-empty")
    arrays = [np.asarray(u, dtype=np.float64) for u in client_updates]
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise ValueError("All client updates must share identical shape")
    if client_weights is None:
        w = np.ones(len(arrays), dtype=np.float64)
    else:
        w = np.asarray(client_weights, dtype=np.float64)
        if w.size != len(arrays) or np.any(w < 0) or float(np.sum(w)) <= 0.0:
            raise ValueError("client_weights must be non-negative with positive sum")
    w = w / np.sum(w)
    agg = np.zeros(shape, dtype=np.float64)
    for weight, arr in zip(w, arrays):
        agg += weight * arr
    return agg


def fedprox_penalty(local_weights: np.ndarray, global_weights: np.ndarray, *, mu: float = 0.01) -> float:
    """Compute FedProx proximal regularization term (mu / 2) * ||w - w_global||^2."""
    if mu < 0.0:
        raise ValueError("mu must be non-negative")
    diff = np.asarray(local_weights, dtype=np.float64) - np.asarray(global_weights, dtype=np.float64)
    return float(0.5 * mu * np.sum(diff ** 2))


def simulate_federated_round(
    global_weights: np.ndarray,
    client_grads: Sequence[np.ndarray],
    client_counts: Sequence[int],
    *,
    lr: float = 0.1,
) -> Dict[str, object]:
    """Execute one FedAvg round from client gradients and return updated global model."""
    updated_locals: List[np.ndarray] = [
        np.asarray(global_weights, dtype=np.float64) - lr * np.asarray(g, dtype=np.float64)
        for g in client_grads
    ]
    new_global = fedavg_aggregate(updated_locals, client_counts)
    delta_norm = float(np.linalg.norm(new_global - global_weights))
    return {
        "global_weights": new_global,
        "delta_norm": round(delta_norm, 6),
        "n_clients": len(client_grads),
    }
