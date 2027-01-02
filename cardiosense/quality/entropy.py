"""ECG heartbeat spectral entropy and sample asymmetry helpers for quality checks."""

from __future__ import annotations

import numpy as np

from cardiosense.signal.spectral import compute_psd
from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def spectral_entropy(signal: object, sampling_rate_hz: float) -> float:
    """Compute normalized Shannon spectral entropy in [0, 1] (1 = white noise)."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=16)
    _, psd = compute_psd(x, fs)
    total = float(np.sum(psd))
    if total <= 0.0:
        return 0.0
    p = psd / total
    p = p[p > 0.0]
    raw_h = float(-np.sum(p * np.log2(p)))
    max_h = float(np.log2(max(psd.size, 2)))
    return min(1.0, max(0.0, raw_h / max_h))


def signal_energy_concentration(signal: object, *, top_fraction: float = 0.1) -> float:
    """Fraction of total L2 energy carried by the top_fraction largest |samples|."""
    x = ensure_1d_signal(signal, min_length=4)
    sq = np.sort(x ** 2)[::-1]
    total = float(np.sum(sq))
    if total <= 0.0:
        return 0.0
    k = max(1, int(round(sq.size * top_fraction)))
    return float(np.sum(sq[:k]) / total)
