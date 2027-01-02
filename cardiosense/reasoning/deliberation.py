"""Test-time compute scaling via multi-view deliberative consensus over ECG segments."""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from cardiosense.reasoning.prm import verify_reasoning_steps
from cardiosense.signal import run_denoise_pipeline, zscore_normalize

PredictFn = Callable[[np.ndarray], np.ndarray]


def allocate_compute_budget(
    *,
    initial_prob: float,
    sqi_score: float,
    max_views: int = 5,
) -> Dict[str, object]:
    """Select fast-path vs deliberative test-time compute based on uncertainty & quality."""
    uncertainty = 1.0 - abs(2.0 * float(initial_prob) - 1.0)  # 1 at p=0.5, 0 at p=0/1
    if sqi_score < 0.55 or uncertainty >= 0.45:
        mode = "deep_deliberation"
        views = max(3, int(max_views))
        reason = "Borderline score or noisy signal triggered expanded test-time verification."
    elif uncertainty >= 0.25 or float(initial_prob) > 0.5:
        mode = "standard_verification"
        views = min(3, max(2, int(max_views)))
        reason = "Moderate uncertainty or positive flag triggered multi-view cross-check."
    else:
        mode = "fast_path"
        views = 1
        reason = "Clean signal with decisive low-risk probability used fast single pass."
    return {
        "mode": mode,
        "allocated_views": views,
        "uncertainty_score": round(uncertainty, 4),
        "reason": reason,
    }


def _collect_views(
    raw_signal: np.ndarray,
    sampling_rate_hz: float,
    window_length: int,
    n_views: int,
) -> List[tuple[str, np.ndarray]]:
    """Build diverse signal views: raw, denoised presets, and shifted temporal windows."""
    views: List[tuple[str, np.ndarray]] = [("raw_head", raw_signal[:window_length])]
    if n_views <= 1:
        return views
    denoised_diag, _ = run_denoise_pipeline(raw_signal, sampling_rate_hz, "diagnostic")
    views.append(("denoised_diagnostic", denoised_diag[:window_length]))
    if n_views >= 3 and raw_signal.size >= window_length + 40:
        mid = (raw_signal.size - window_length) // 2
        views.append(("raw_center_window", raw_signal[mid : mid + window_length]))
    if n_views >= 4:
        denoised_wear, _ = run_denoise_pipeline(raw_signal, sampling_rate_hz, "wearable")
        views.append(("denoised_wearable", denoised_wear[:window_length]))
    if n_views >= 5 and raw_signal.size >= window_length + 80:
        views.append(("raw_tail_window", raw_signal[-window_length:]))
    return views[:n_views]


def deliberate_on_ecg(
    raw_signal: np.ndarray,
    *,
    sampling_rate_hz: float,
    predict_fn: PredictFn,
    sqi_score: float,
    r_peak_count: int,
    window_length: int = 400,
    max_views: int = 5,
    decision_threshold: float = 0.5,
) -> Dict[str, object]:
    """Run adaptive test-time compute: evaluate hypothesis views and PRM-verify result."""
    raw = np.asarray(raw_signal, dtype=np.float64).reshape(-1)
    if raw.size < window_length:
        raise ValueError(f"Need at least {window_length} samples, got {raw.size}")
    init_norm = zscore_normalize(raw[:window_length])
    init_prob = float(np.asarray(predict_fn(init_norm.reshape(1, window_length, 1))).reshape(-1)[0])
    init_prob = min(max(init_prob, 0.0), 1.0)

    budget = allocate_compute_budget(initial_prob=init_prob, sqi_score=sqi_score, max_views=max_views)
    views = _collect_views(raw, sampling_rate_hz, window_length, int(budget["allocated_views"]))  # type: ignore[arg-type]

    hypotheses: List[Dict[str, object]] = []
    probs: List[float] = []
    for name, seg in views:
        norm = zscore_normalize(seg)
        p = float(np.asarray(predict_fn(norm.reshape(1, window_length, 1))).reshape(-1)[0])
        p = min(max(p, 0.0), 1.0)
        probs.append(p)
        hypotheses.append(
            {
                "view": name,
                "probability_abnormal": round(p, 5),
                "vote": "Abnormal" if p > decision_threshold else "Normal",
            }
        )

    mean_p = float(np.mean(probs))
    std_p = float(np.std(probs))
    consensus_label = "Abnormal" if mean_p > decision_threshold else "Normal"
    unanimous = len({h["vote"] for h in hypotheses}) == 1
    borderline = 0.35 <= mean_p <= 0.65
    conformal_set_size = 1 if (unanimous and not borderline and std_p < 0.15 and sqi_score >= 0.5) else 2

    prm = verify_reasoning_steps(
        sqi_score=sqi_score,
        r_peak_count=r_peak_count,
        probability_abnormal=mean_p,
        conformal_set_size=conformal_set_size,
        has_disclaimer=True,
    )
    return {
        "compute_budget": budget,
        "hypotheses": hypotheses,
        "consensus_probability": round(mean_p, 5),
        "view_std": round(std_p, 5),
        "consensus_label": consensus_label,
        "unanimous": unanimous,
        "prm_verification": prm,
    }
