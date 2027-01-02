"""Conditional Flow Matching (CFM) optimal-transport path, loss, and ODE samplers."""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np

VectorFieldFn = Callable[[np.ndarray, float], np.ndarray]


def ot_flow_interpolate(
    x0_noise: np.ndarray,
    x1_data: np.ndarray,
    t: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Straight-line optimal transport path x_t = (1-t) x_0 + t x_1 and target velocity."""
    if not (0.0 <= t <= 1.0):
        raise ValueError("Flow time t must lie in [0, 1]")
    x0 = np.asarray(x0_noise, dtype=np.float64)
    x1 = np.asarray(x1_data, dtype=np.float64)
    if x0.shape != x1.shape:
        raise ValueError("x0_noise and x1_data must share shape")
    x_t = (1.0 - t) * x0 + t * x1
    target_v = x1 - x0
    return x_t, target_v


def flow_matching_loss(predicted_v: np.ndarray, target_v: np.ndarray) -> float:
    """Conditional Flow Matching MSE objective."""
    pv = np.asarray(predicted_v, dtype=np.float64)
    tv = np.asarray(target_v, dtype=np.float64)
    return float(np.mean((pv - tv) ** 2))


def sample_euler_ode(
    velocity_fn: VectorFieldFn,
    x0_noise: np.ndarray,
    *,
    n_steps: int = 20,
) -> np.ndarray:
    """Integrate learned velocity field from t=0 to t=1 using Euler ODE steps."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    x = np.asarray(x0_noise, dtype=np.float64).copy()
    dt = 1.0 / float(n_steps)
    for k in range(n_steps):
        t = k * dt
        x = x + dt * np.asarray(velocity_fn(x, t), dtype=np.float64)
    return x


def sample_midpoint_ode(
    velocity_fn: VectorFieldFn,
    x0_noise: np.ndarray,
    *,
    n_steps: int = 10,
) -> np.ndarray:
    """Second-order RK2 midpoint ODE solver for straight-line Flow Matching sampling."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    x = np.asarray(x0_noise, dtype=np.float64).copy()
    dt = 1.0 / float(n_steps)
    for k in range(n_steps):
        t = k * dt
        v1 = np.asarray(velocity_fn(x, t), dtype=np.float64)
        mid = x + 0.5 * dt * v1
        v2 = np.asarray(velocity_fn(mid, t + 0.5 * dt), dtype=np.float64)
        x = x + dt * v2
    return x
