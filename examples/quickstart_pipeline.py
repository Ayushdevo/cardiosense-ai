"""Runnable quickstart example demonstrating end-to-end CardioSense v2 signal + AI pipeline."""

from __future__ import annotations

import json

import numpy as np

from cardiosense.pipeline import run_analysis_pipeline


def make_demo_ecg(fs: float = 360.0, seconds: float = 6.0) -> np.ndarray:
    t = np.arange(int(fs * seconds)) / fs
    sig = 0.02 * np.sin(2.0 * np.pi * 0.8 * t)
    for center in np.arange(0.4, seconds - 0.3, 0.82):
        sig += np.exp(-((t - center) / 0.012) ** 2)
        sig -= 0.15 * np.exp(-((t - (center - 0.025)) / 0.008) ** 2)
        sig -= 0.22 * np.exp(-((t - (center + 0.028)) / 0.010) ** 2)
        sig += 0.28 * np.exp(-((t - (center + 0.24)) / 0.045) ** 2)
    return sig


def main() -> None:
    ecg = make_demo_ecg()
    out = run_analysis_pipeline(
        ecg,
        sampling_rate_hz=360.0,
        predict_fn=lambda batch: np.full((batch.shape[0], 1), 0.14),
        include_xai=True,
        include_fhir=True,
    )
    print(json.dumps({k: out[k] for k in ("result", "confidence", "heart_rate", "total_latency_ms")}, indent=2))
    print("Triage:", out["clinical_report"]["triage"]["label"])


if __name__ == "__main__":
    main()
