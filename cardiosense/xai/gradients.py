"""Gradient-based explainability (Integrated Gradients, SmoothGrad, Input*Grad)."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _require_tf():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for gradient-based attribution") from exc
    return tf


def input_gradient_attribution(model: object, signal_window: np.ndarray) -> np.ndarray:
    """Compute Gradient x Input saliency for a Keras 1D ECG classifier."""
    tf = _require_tf()
    x = np.asarray(signal_window, dtype=np.float32).reshape(1, -1, 1)
    inp = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        tape.watch(inp)
        pred = model(inp, training=False)  # type: ignore[operator]
        target = tf.reshape(pred, (-1,))[0]
    grads = tape.gradient(target, inp)
    if grads is None:
        return np.zeros(x.shape[1], dtype=np.float64)
    return np.asarray((grads * inp).numpy(), dtype=np.float64).reshape(-1)


def integrated_gradients_1d(
    model: object,
    signal_window: np.ndarray,
    *,
    baseline: Optional[np.ndarray] = None,
    steps: int = 32,
) -> np.ndarray:
    """Compute Integrated Gradients attribution using Riemann midpoint rule."""
    tf = _require_tf()
    if steps < 1:
        raise ValueError("steps must be >= 1")
    x = np.asarray(signal_window, dtype=np.float32).reshape(1, -1, 1)
    base = (
        np.zeros_like(x)
        if baseline is None
        else np.asarray(baseline, dtype=np.float32).reshape(x.shape)
    )
    alphas = np.linspace(0.5 / steps, 1.0 - 0.5 / steps, steps, dtype=np.float32).reshape(-1, 1, 1)
    interpolated = base + alphas * (x - base)
    inp = tf.convert_to_tensor(interpolated)
    with tf.GradientTape() as tape:
        tape.watch(inp)
        preds = model(inp, training=False)  # type: ignore[operator]
        targets = tf.reduce_sum(tf.reshape(preds, (steps, -1))[:, 0])
    grads = tape.gradient(targets, inp)
    if grads is None:
        return np.zeros(x.shape[1], dtype=np.float64)
    avg_grads = np.mean(grads.numpy(), axis=0, keepdims=True)
    ig = (x - base) * avg_grads
    return np.asarray(ig, dtype=np.float64).reshape(-1)


def smoothgrad_1d(
    model: object,
    signal_window: np.ndarray,
    *,
    n_samples: int = 16,
    noise_std: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """Average Gradient x Input attributions over Gaussian-perturbed copies."""
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    rng = np.random.default_rng(seed)
    x = np.asarray(signal_window, dtype=np.float64).reshape(-1)
    acc = np.zeros_like(x)
    for _ in range(n_samples):
        noisy = x + rng.normal(0.0, noise_std, size=x.shape)
        acc += input_gradient_attribution(model, noisy)
    return acc / float(n_samples)
