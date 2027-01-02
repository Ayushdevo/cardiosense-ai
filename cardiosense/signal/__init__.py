"""Signal conditioning, filtering, resampling, and spectral helpers."""

from __future__ import annotations

from cardiosense.signal.filters import (
    butter_bandpass,
    butter_highpass,
    butter_lowpass,
    notch_filter,
    remove_baseline_median,
    smooth_savgol,
)
from cardiosense.signal.normalization import (
    clip_outliers_sigma,
    minmax_normalize,
    remove_dc,
    robust_mad_normalize,
    zscore_normalize,
)
from cardiosense.signal.pipeline import DenoiseConfig, PRESETS, get_preset, run_denoise_pipeline
from cardiosense.signal.resampling import align_center_crop_or_pad, resample_ecg, segment_signal
from cardiosense.signal.spectral import ECG_BANDS_HZ, band_power, compute_psd, ecg_band_power_profile
from cardiosense.signal.validation import ensure_1d_signal, ensure_2d_multilead, ensure_sampling_rate

__all__ = [
    "DenoiseConfig",
    "ECG_BANDS_HZ",
    "PRESETS",
    "align_center_crop_or_pad",
    "band_power",
    "butter_bandpass",
    "butter_highpass",
    "butter_lowpass",
    "clip_outliers_sigma",
    "compute_psd",
    "ecg_band_power_profile",
    "ensure_1d_signal",
    "ensure_2d_multilead",
    "ensure_sampling_rate",
    "get_preset",
    "minmax_normalize",
    "notch_filter",
    "remove_baseline_median",
    "remove_dc",
    "resample_ecg",
    "robust_mad_normalize",
    "run_denoise_pipeline",
    "segment_signal",
    "smooth_savgol",
    "zscore_normalize",
]
