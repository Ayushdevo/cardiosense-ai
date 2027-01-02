"""Frequency-domain HRV metrics via Lomb-Scargle periodogram on uneven RR series."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.signal import lombscargle

from cardiosense.signal.spectral import band_power


def frequency_domain_hrv(rr_ms: np.ndarray) -> Dict[str, float | None]:
    """Estimate VLF (0.003-0.04), LF (0.04-0.15), HF (0.15-0.4 Hz) HRV powers."""
    rr = np.asarray(rr_ms, dtype=np.float64).reshape(-1)
    rr = rr[np.isfinite(rr) & (rr > 0.0)]
    if rr.size < 8:
        return {
            "vlf_power": None,
            "lf_power": None,
            "hf_power": None,
            "lf_hf_ratio": None,
            "lf_nu": None,
            "hf_nu": None,
            "total_power": None,
        }
    t_sec = np.cumsum(rr) / 1000.0
    t_sec -= t_sec[0]
    if t_sec[-1] < 10.0:
        return {
            "vlf_power": None,
            "lf_power": None,
            "hf_power": None,
            "lf_hf_ratio": None,
            "lf_nu": None,
            "hf_nu": None,
            "total_power": None,
        }
    rr_centered = rr - float(np.mean(rr))
    freqs = np.linspace(0.003, 0.45, 512)
    angular = 2.0 * np.pi * freqs
    psd = lombscargle(t_sec, rr_centered, angular, normalize=False)
    vlf = band_power(freqs, psd, 0.003, 0.04)
    lf = band_power(freqs, psd, 0.04, 0.15)
    hf = band_power(freqs, psd, 0.15, 0.40)
    total = vlf + lf + hf
    lf_hf_denom = lf + hf
    return {
        "vlf_power": round(vlf, 3),
        "lf_power": round(lf, 3),
        "hf_power": round(hf, 3),
        "lf_hf_ratio": round(lf / hf, 3) if hf > 1e-12 else None,
        "lf_nu": round(100.0 * lf / lf_hf_denom, 2) if lf_hf_denom > 1e-12 else None,
        "hf_nu": round(100.0 * hf / lf_hf_denom, 2) if lf_hf_denom > 1e-12 else None,
        "total_power": round(total, 3),
    }
