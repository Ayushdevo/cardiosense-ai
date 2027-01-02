"""Multi-scale Ricker (Mexican hat) wavelet energy features for QRS detection."""

from __future__ import annotations

from typing import Dict

import numpy as np

from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def ricker_wavelet(points: int, width: float) -> np.ndarray:
    """Compute normalized Ricker (Mexican hat) wavelet without deprecated scipy helper."""
    a = float(width)
    vec = np.arange(0, points, dtype=np.float64) - (points - 1.0) / 2.0
    x_sq = (vec / a) ** 2
    norm = 2.0 / (np.sqrt(3.0 * a) * (np.pi ** 0.25))
    return norm * (1.0 - x_sq) * np.exp(-0.5 * x_sq)


def cwt_ricker_energy(
    signal: object,
    sampling_rate_hz: float,
    scales_ms: tuple[float, ...] = (15.0, 25.0, 40.0),
) -> Dict[str, np.ndarray]:
    """Compute multi-scale Ricker wavelet response energies matching QRS widths."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=16)
    outputs: Dict[str, np.ndarray] = {}
    for ms in scales_ms:
        width = max(1.0, fs * ms / 1000.0)
        n_pts = max(7, int(round(width * 8)))
        if n_pts % 2 == 0:
            n_pts += 1
        wav = ricker_wavelet(n_pts, width)
        resp = np.convolve(x, wav, mode="same")
        outputs[f"scale_{int(ms)}ms"] = resp ** 2
    return outputs
