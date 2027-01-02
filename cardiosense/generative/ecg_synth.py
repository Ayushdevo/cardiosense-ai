"""Physics-informed parametric ECG waveform synthesizer for safe synthetic testing."""

from __future__ import annotations

from typing import Dict

import numpy as np


MORPHOLOGY_PROFILES: Dict[str, Dict[str, float]] = {
    "normal_sinus": {"hr_bpm": 72.0, "qrs_width_s": 0.014, "t_delay_s": 0.24, "st_shift": 0.0, "rr_jitter": 0.02},
    "sinus_brady": {"hr_bpm": 48.0, "qrs_width_s": 0.014, "t_delay_s": 0.27, "st_shift": 0.0, "rr_jitter": 0.02},
    "sinus_tachy": {"hr_bpm": 122.0, "qrs_width_s": 0.013, "t_delay_s": 0.17, "st_shift": 0.0, "rr_jitter": 0.02},
    "irregular_rr_proxy": {"hr_bpm": 92.0, "qrs_width_s": 0.014, "t_delay_s": 0.21, "st_shift": 0.0, "rr_jitter": 0.22},
    "wide_qrs_proxy": {"hr_bpm": 76.0, "qrs_width_s": 0.032, "t_delay_s": 0.26, "st_shift": -0.05, "rr_jitter": 0.02},
    "prolonged_qt_proxy": {"hr_bpm": 68.0, "qrs_width_s": 0.014, "t_delay_s": 0.36, "st_shift": 0.0, "rr_jitter": 0.02},
    "st_elevation_proxy": {"hr_bpm": 86.0, "qrs_width_s": 0.015, "t_delay_s": 0.22, "st_shift": 0.22, "rr_jitter": 0.03},
}


def synthesize_ecg(
    profile: str = "normal_sinus",
    *,
    duration_s: float = 6.0,
    sampling_rate_hz: float = 360.0,
    noise_std: float = 0.01,
    seed: int = 0,
) -> np.ndarray:
    """Generate a synthetic P-Q-R-S-T ECG signal for demos, QA, and counterfactual testing.

    Strictly synthetic educational simulation; does not represent real patient physiology.
    """
    if profile not in MORPHOLOGY_PROFILES:
        raise ValueError(f"Unknown morphology profile {profile!r}. Choose from {sorted(MORPHOLOGY_PROFILES)}")
    cfg = MORPHOLOGY_PROFILES[profile]
    rng = np.random.default_rng(seed)
    n_samples = max(64, int(round(duration_s * sampling_rate_hz)))
    t = np.arange(n_samples, dtype=np.float64) / sampling_rate_hz
    sig = 0.015 * np.sin(2.0 * np.pi * 0.25 * t)

    base_rr = 60.0 / cfg["hr_bpm"]
    cursor = 0.30
    while cursor < duration_s - 0.10:
        jitter = float(rng.normal(0.0, cfg["rr_jitter"] * base_rr))
        rr = max(0.32, base_rr + jitter)
        qrs_w = cfg["qrs_width_s"]
        if profile != "irregular_rr_proxy":
            sig += 0.14 * np.exp(-((t - (cursor - 0.16)) / 0.025) ** 2)  # P-wave
        sig -= 0.14 * np.exp(-((t - (cursor - 0.028)) / (0.65 * qrs_w)) ** 2)  # Q-wave
        sig += 1.00 * np.exp(-((t - cursor) / qrs_w) ** 2)  # R-wave
        sig -= 0.24 * np.exp(-((t - (cursor + 0.032)) / (0.75 * qrs_w)) ** 2)  # S-wave
        if cfg["st_shift"] != 0.0:
            sig += cfg["st_shift"] * np.exp(-((t - (cursor + 0.10)) / 0.045) ** 2)  # ST shift
        sig += 0.28 * np.exp(-((t - (cursor + cfg["t_delay_s"])) / 0.048) ** 2)  # T-wave
        cursor += rr

    if noise_std > 0.0:
        sig += rng.normal(0.0, noise_std, size=n_samples)
    return sig
