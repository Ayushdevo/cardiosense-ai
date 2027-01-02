"""Composite ECG Signal Quality Assessment (SQA) gate."""

from __future__ import annotations

from typing import List

from cardiosense.quality.metrics import (
    SignalQualityReport,
    baseline_drift_ratio,
    emg_noise_ratio,
    estimate_snr_db,
    flatline_fraction,
    jump_discontinuity_count,
    kurtosis_sqi,
    likely_lead_inverted,
    saturation_fraction,
    skewness_sqi,
)
from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def _grade(score: float) -> str:
    if score >= 0.80:
        return "excellent"
    if score >= 0.60:
        return "acceptable"
    if score >= 0.35:
        return "poor"
    return "unusable"


def assess_signal_quality(signal: object, sampling_rate_hz: float) -> SignalQualityReport:
    """Evaluate ECG signal quality and return a composite score in [0, 1] with warnings."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=16)

    snr = estimate_snr_db(x, fs)
    kurt = kurtosis_sqi(x)
    skw = skewness_sqi(x)
    flat = flatline_fraction(x)
    sat = saturation_fraction(x)
    jumps = jump_discontinuity_count(x)
    drift = baseline_drift_ratio(x, fs)
    emg = emg_noise_ratio(x, fs)
    inverted = likely_lead_inverted(x)

    warnings: List[str] = []
    score = 1.0

    if flat > 0.25:
        score -= min(0.55, flat)
        warnings.append("Excessive flatline segments detected (possible electrode disconnection).")
    if sat > 0.15:
        score -= min(0.45, sat)
        warnings.append("Signal clipping or rail saturation detected.")
    if drift > 0.35:
        score -= min(0.30, (drift - 0.25) * 0.6)
        warnings.append("Strong low-frequency baseline wander detected.")
    if emg > 0.25:
        score -= min(0.35, (emg - 0.15) * 0.8)
        warnings.append("High-frequency muscle/EMG noise detected.")
    if snr < 5.0:
        score -= min(0.35, (5.0 - snr) * 0.03)
        warnings.append("Low in-band SNR; consider denoising or re-acquiring the recording.")
    if jumps > 5:
        score -= min(0.25, jumps * 0.015)
        warnings.append(f"Detected {jumps} abrupt step discontinuities (motion artifacts).")
    if abs(kurt) < 0.5:
        score -= 0.10
        warnings.append("Low kurtosis indicates weak or absent QRS impulsiveness.")
    if inverted:
        warnings.append("Lead polarity appears inverted (negative QRS deflections dominate).")

    composite = max(0.0, min(1.0, round(score, 4)))
    return SignalQualityReport(
        composite_score=composite,
        grade=_grade(composite),
        snr_db=round(snr, 3),
        kurtosis=round(kurt, 4),
        skewness=round(skw, 4),
        flatline_fraction=round(flat, 4),
        saturation_fraction=round(sat, 4),
        jump_count=jumps,
        baseline_drift_ratio=round(drift, 4),
        emg_noise_ratio=round(emg, 4),
        likely_inverted=inverted,
        warnings=warnings,
    )
