"""Model-agnostic 1D occlusion sensitivity attribution for ECG waveforms."""

from __future__ import annotations

from typing import Callable

import numpy as np


PredictFn = Callable[[np.ndarray], np.ndarray]


def _scalar_scores(predict_fn: PredictFn, batch: np.ndarray) -> np.ndarray:
    raw = np.asarray(predict_fn(batch), dtype=np.float64)
    return raw.reshape(batch.shape[0], -1)[:, 0]


def occlusion_sensitivity_1d(
    predict_fn: PredictFn,
    signal_window: np.ndarray,
    *,
    window_size: int = 20,
    stride: int = 10,
    baseline_value: float = 0.0,
) -> np.ndarray:
    """Compute signed importance score per sample by sliding-window occlusion.

    Returns a 1D float64 array matching signal_window length, where positive values
    indicate regions whose removal lowers the predicted abnormality probability.
    """
    x = np.asarray(signal_window, dtype=np.float64).reshape(-1)
    if x.size < 4:
        raise ValueError("signal_window must have at least 4 samples")
    win = max(1, min(int(window_size), x.size))
    step = max(1, int(stride))

    starts = list(range(0, max(1, x.size - win + 1), step))
    if starts[-1] + win < x.size:
        starts.append(x.size - win)

    base_batch = x.reshape(1, x.size, 1)
    base_score = float(_scalar_scores(predict_fn, base_batch)[0])

    masked_batch = np.repeat(base_batch, len(starts), axis=0)
    for idx, s in enumerate(starts):
        masked_batch[idx, s : s + win, 0] = baseline_value

    masked_scores = _scalar_scores(predict_fn, masked_batch)
    deltas = base_score - masked_scores

    accum = np.zeros(x.size, dtype=np.float64)
    counts = np.zeros(x.size, dtype=np.float64)
    for s, delta in zip(starts, deltas):
        accum[s : s + win] += delta
        counts[s : s + win] += 1.0

    counts = np.where(counts == 0.0, 1.0, counts)
    return accum / counts


def normalize_attribution(attribution: np.ndarray, *, absolute: bool = True) -> np.ndarray:
    """Scale attribution vector into [0, 1] (or [-1, 1] if signed)."""
    arr = np.asarray(attribution, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr
    if absolute:
        mag = np.abs(arr)
        peak = float(np.max(mag))
        return mag / peak if peak > 1e-12 else np.zeros_like(mag)
    peak = float(np.max(np.abs(arr)))
    return arr / peak if peak > 1e-12 else np.zeros_like(arr)
