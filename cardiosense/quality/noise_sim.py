"""Synthetic ECG artifact generator for stress-testing denoising and quality gates."""

from __future__ import annotations

import numpy as np

from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def inject_powerline_noise(
    signal: object,
    sampling_rate_hz: float,
    *,
    freq_hz: float = 50.0,
    amplitude: float = 0.2,
) -> np.ndarray:
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal)
    t = np.arange(x.size, dtype=np.float64) / fs
    return x + amplitude * np.sin(2.0 * np.pi * freq_hz * t)


def inject_emg_burst(
    signal: object,
    *,
    start_ratio: float = 0.3,
    end_ratio: float = 0.6,
    std: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    x = ensure_1d_signal(signal)
    out = x.copy()
    lo = max(0, min(x.size, int(x.size * start_ratio)))
    hi = max(lo, min(x.size, int(x.size * end_ratio)))
    rng = np.random.default_rng(seed)
    out[lo:hi] += rng.normal(0.0, std, size=(hi - lo))
    return out


def inject_motion_step(signal: object, index: int, *, step_amplitude: float = 2.0) -> np.ndarray:
    x = ensure_1d_signal(signal)
    out = x.copy()
    idx = max(0, min(x.size - 1, int(index)))
    out[idx:] += step_amplitude
    return out
