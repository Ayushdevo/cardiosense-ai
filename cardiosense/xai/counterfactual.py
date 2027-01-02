"""Minimal-perturbation counterfactual waveform search for ECG explainability."""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np


def find_counterfactual_segment(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    signal_window: np.ndarray,
    *,
    target_threshold: float = 0.5,
    n_segments: int = 10,
    blend_steps: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
) -> Dict[str, object]:
    """Identify the smallest segment blend toward baseline that flips the class call."""
    x = np.asarray(signal_window, dtype=np.float64).reshape(-1)
    base_prob = float(np.asarray(predict_fn(x.reshape(1, -1, 1))).reshape(-1)[0])
    orig_class = int(base_prob > target_threshold)
    seg_len = max(1, x.size // max(1, int(n_segments)))

    for alpha in blend_steps:
        for seg_idx in range(n_segments):
            lo = seg_idx * seg_len
            hi = x.size if seg_idx == n_segments - 1 else min(x.size, lo + seg_len)
            cand = x.copy()
            cand[lo:hi] = (1.0 - alpha) * x[lo:hi]
            prob = float(np.asarray(predict_fn(cand.reshape(1, -1, 1))).reshape(-1)[0])
            if int(prob > target_threshold) != orig_class:
                return {
                    "flipped": True,
                    "original_prob": round(base_prob, 4),
                    "counterfactual_prob": round(prob, 4),
                    "segment_start": lo,
                    "segment_end": hi,
                    "attenuation_alpha": alpha,
                }
    return {
        "flipped": False,
        "original_prob": round(base_prob, 4),
        "counterfactual_prob": round(base_prob, 4),
        "segment_start": None,
        "segment_end": None,
        "attenuation_alpha": None,
    }
