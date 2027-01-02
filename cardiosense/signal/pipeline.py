"""Configurable multi-stage ECG denoising pipeline with named clinical presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np

from cardiosense.signal.filters import (
    butter_bandpass,
    notch_filter,
    remove_baseline_median,
    smooth_savgol,
)
from cardiosense.signal.normalization import clip_outliers_sigma
from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


@dataclass(frozen=True)
class DenoiseConfig:
    """Configuration for multi-stage ECG signal conditioning."""

    name: str = "diagnostic"
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    notch_hz: float | None = 50.0
    notch_q: float = 30.0
    median_baseline_ms: float | None = None
    savgol_window: int | None = None
    savgol_polyorder: int = 3
    clip_sigma: float | None = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


PRESETS: Dict[str, DenoiseConfig] = {
    "diagnostic": DenoiseConfig(
        name="diagnostic",
        bandpass_low_hz=0.5,
        bandpass_high_hz=40.0,
        notch_hz=50.0,
        notch_q=30.0,
    ),
    "diagnostic_60hz": DenoiseConfig(
        name="diagnostic_60hz",
        bandpass_low_hz=0.5,
        bandpass_high_hz=40.0,
        notch_hz=60.0,
        notch_q=30.0,
    ),
    "qrs_enhance": DenoiseConfig(
        name="qrs_enhance",
        bandpass_low_hz=5.0,
        bandpass_high_hz=15.0,
        notch_hz=None,
    ),
    "wearable": DenoiseConfig(
        name="wearable",
        bandpass_low_hz=0.7,
        bandpass_high_hz=35.0,
        notch_hz=50.0,
        median_baseline_ms=200.0,
        savgol_window=9,
        clip_sigma=6.0,
    ),
    "minimal": DenoiseConfig(
        name="minimal",
        bandpass_low_hz=0.5,
        bandpass_high_hz=45.0,
        notch_hz=None,
    ),
}


def get_preset(name: str) -> DenoiseConfig:
    """Lookup a named denoising preset."""
    key = name.strip().lower()
    if key not in PRESETS:
        raise ValueError(f"Unknown denoise preset {name!r}. Choose from {sorted(PRESETS)}")
    return PRESETS[key]


def run_denoise_pipeline(
    signal: object,
    sampling_rate_hz: float,
    config: DenoiseConfig | str = "diagnostic",
) -> Tuple[np.ndarray, List[str]]:
    """Run configured denoising stages and return (conditioned_signal, applied_steps)."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    cfg = get_preset(config) if isinstance(config, str) else config
    x = ensure_1d_signal(signal, min_length=16)
    nyquist = 0.5 * fs
    steps: List[str] = []

    if cfg.clip_sigma is not None:
        x = clip_outliers_sigma(x, n_sigma=cfg.clip_sigma)
        steps.append(f"clip_sigma({cfg.clip_sigma})")

    if cfg.median_baseline_ms is not None:
        x = remove_baseline_median(x, fs, window_ms=cfg.median_baseline_ms)
        steps.append(f"median_baseline({cfg.median_baseline_ms}ms)")

    high_hz = min(cfg.bandpass_high_hz, nyquist * 0.95)
    if 0.0 < cfg.bandpass_low_hz < high_hz:
        x = butter_bandpass(x, fs, low_hz=cfg.bandpass_low_hz, high_hz=high_hz)
        steps.append(f"butter_bandpass({cfg.bandpass_low_hz}-{high_hz:.1f}Hz)")

    if cfg.notch_hz is not None and 0.0 < cfg.notch_hz < nyquist * 0.98:
        x = notch_filter(x, fs, freq_hz=cfg.notch_hz, quality_factor=cfg.notch_q)
        steps.append(f"notch({cfg.notch_hz}Hz)")

    if cfg.savgol_window is not None and x.size >= cfg.savgol_window:
        x = smooth_savgol(x, window_length=cfg.savgol_window, polyorder=cfg.savgol_polyorder)
        steps.append(f"savgol({cfg.savgol_window})")

    return x, steps
