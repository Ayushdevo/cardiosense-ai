"""Auditable step-based agentic ECG analysis pipeline."""

from __future__ import annotations

import time
from typing import Callable, Dict, List

import numpy as np

from cardiosense.clinical import (
    build_fhir_r4_bundle,
    build_structured_report,
    compute_triage_decision,
    create_audit_record,
)
from cardiosense.hrv import analyze_hrv_and_morphology
from cardiosense.pipeline.reflection import reflect_on_analysis
from cardiosense.quality import assess_signal_quality
from cardiosense.signal import run_denoise_pipeline, zscore_normalize
from cardiosense.uncertainty import default_binary_conformal, should_defer
from cardiosense.xai import (
    occlusion_sensitivity_1d,
    region_attribution_breakdown,
    summarize_explanation,
    top_salient_intervals,
)

PredictFn = Callable[[np.ndarray], np.ndarray]


def run_analysis_pipeline(
    raw_signal: np.ndarray,
    *,
    sampling_rate_hz: float,
    predict_fn: PredictFn,
    window_length: int = 400,
    decision_threshold: float = 0.5,
    denoise_preset: str = "diagnostic",
    model_id: str = "cnn_mitbih_v1",
    include_xai: bool = True,
    include_fhir: bool = False,
) -> Dict[str, object]:
    """Execute end-to-end ECG AI v2 analysis with timing trace and self-check reflection."""
    t_total = time.perf_counter()
    trace: List[Dict[str, object]] = []

    def _mark(stage: str, start: float, status: str = "ok") -> None:
        trace.append(
            {
                "stage": stage,
                "status": status,
                "elapsed_ms": round((time.perf_counter() - start) * 1000.0, 2),
            }
        )

    raw = np.asarray(raw_signal, dtype=np.float64).reshape(-1)
    if raw.size < window_length:
        raise ValueError(f"Need at least {window_length} samples, got {raw.size}")

    t0 = time.perf_counter()
    sqi_report = assess_signal_quality(raw, sampling_rate_hz)
    _mark("quality_gate", t0)

    t0 = time.perf_counter()
    denoised, denoise_steps = run_denoise_pipeline(raw, sampling_rate_hz, denoise_preset)
    _mark("denoise", t0)

    t0 = time.perf_counter()
    hrv_report = analyze_hrv_and_morphology(denoised, sampling_rate_hz)
    td = hrv_report["time_domain"]
    hr_raw = td.get("mean_hr_bpm") if isinstance(td, dict) else None
    heart_rate = int(round(float(hr_raw))) if isinstance(hr_raw, (int, float)) else None
    _mark("hrv_and_morphology", t0)

    t0 = time.perf_counter()
    cnn_window = zscore_normalize(raw[:window_length])
    prob_raw = float(np.asarray(predict_fn(cnn_window.reshape(1, window_length, 1))).reshape(-1)[0])
    prob_raw = min(max(prob_raw, 0.0), 1.0)
    result = "Abnormal" if prob_raw > decision_threshold else "Normal"
    confidence = round((prob_raw if prob_raw > decision_threshold else 1.0 - prob_raw) * 100.0, 2)
    _mark("model_inference", t0)

    t0 = time.perf_counter()
    conformal = default_binary_conformal(alpha=0.10).predict_set(prob_raw)
    defer = should_defer(
        prob_raw,
        sqi_score=sqi_report.composite_score,
        conformal_set_size=int(conformal["set_size"]),  # type: ignore[arg-type]
    )
    uncertainty = {
        "probability_abnormal": round(prob_raw, 5),
        "conformal": conformal,
        "deferral_policy": defer,
        "calibration_note": "Uses conservative uncalibrated conformal proxy until cohort calibration.",
    }
    _mark("uncertainty_and_conformal", t0)

    xai_payload: Dict[str, object] = {}
    xai_summary = ""
    if include_xai:
        t0 = time.perf_counter()
        attr = occlusion_sensitivity_1d(predict_fn, cnn_window, window_size=20, stride=20)
        peaks_in_win = np.asarray(
            [p for p in hrv_report["r_peaks"] if 0 <= p < window_length],  # type: ignore[union-attr]
            dtype=np.int64,
        )
        top_ints = top_salient_intervals(attr, sampling_rate_hz, top_k=3)
        breakdown = region_attribution_breakdown(attr, peaks_in_win, sampling_rate_hz)
        xai_summary = summarize_explanation(top_ints, breakdown, method="occlusion_1d")
        xai_payload = {
            "method": "occlusion_1d",
            "top_intervals": top_ints,
            "region_breakdown": breakdown,
            "summary": xai_summary,
            "attribution": np.round(attr, 5).tolist(),
        }
        _mark("explainability", t0)

    t0 = time.perf_counter()
    triage = compute_triage_decision(
        result=result,
        probability_abnormal=prob_raw,
        sqi_score=sqi_report.composite_score,
        conformal_set_size=int(conformal["set_size"]),  # type: ignore[arg-type]
        heart_rate_bpm=heart_rate,
    )
    report = build_structured_report(
        result=result,
        probability_abnormal=prob_raw,
        confidence_pct=confidence,
        heart_rate_bpm=heart_rate,
        sqi_grade=sqi_report.grade,
        sqi_score=sqi_report.composite_score,
        triage=triage,
        xai_summary=xai_summary,
        hrv_summary=td if isinstance(td, dict) else None,
        intervals=hrv_report.get("intervals") if isinstance(hrv_report.get("intervals"), dict) else None,  # type: ignore[arg-type]
    )
    _mark("clinical_report", t0)

    t0 = time.perf_counter()
    reflection_flags = reflect_on_analysis(
        result=result,
        probability_abnormal=prob_raw,
        sqi_score=sqi_report.composite_score,
        heart_rate_bpm=heart_rate,
        r_peak_count=int(hrv_report["r_peak_count"]),  # type: ignore[arg-type]
        conformal_set_size=int(conformal["set_size"]),  # type: ignore[arg-type]
    )
    _mark("reflection_check", t0)

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    audit = create_audit_record(
        signal=raw,
        model_id=model_id,
        config_snapshot={
            "sampling_rate_hz": sampling_rate_hz,
            "window_length": window_length,
            "decision_threshold": decision_threshold,
            "denoise_preset": denoise_preset,
        },
        result=result,
        triage_tier=triage.tier,
        sqi_score=sqi_report.composite_score,
        latency_ms=total_ms,
    )

    payload: Dict[str, object] = {
        "schema_version": "2.0.0",
        "result": result,
        "confidence": confidence,
        "heart_rate": heart_rate,
        "advice": triage.action,
        "signal_quality": sqi_report.to_dict(),
        "denoising": {"preset": denoise_preset, "steps": denoise_steps},
        "hrv": hrv_report,
        "uncertainty": uncertainty,
        "explainability": xai_payload,
        "clinical_report": report.to_dict(),
        "reflection_flags": reflection_flags,
        "pipeline_trace": trace,
        "total_latency_ms": total_ms,
        "audit": audit,
    }
    if include_fhir:
        payload["fhir_bundle"] = build_fhir_r4_bundle(payload)
    return payload
