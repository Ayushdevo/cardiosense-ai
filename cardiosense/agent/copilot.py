"""Stateful tool-calling clinical ECG copilot with test-time compute escalation."""

from __future__ import annotations

import time
from typing import Callable, Dict, List

import numpy as np

from cardiosense.clinical import SAFETY_DISCLAIMER, build_fhir_r4_bundle
from cardiosense.pipeline import run_analysis_pipeline
from cardiosense.reasoning import compare_longitudinal_ecgs, deliberate_on_ecg
from cardiosense.screening import build_draft_service_request

PredictFn = Callable[[np.ndarray], np.ndarray]


def run_agentic_ecg_copilot(
    raw_signal: np.ndarray,
    *,
    sampling_rate_hz: float,
    predict_fn: PredictFn,
    prior_analysis: Dict[str, object] | None = None,
    window_length: int = 400,
    decision_threshold: float = 0.5,
    max_views: int = 5,
) -> Dict[str, object]:
    """Execute an auditable multi-tool clinical reasoning loop over an ECG recording.

    Workflow:
      1. Base pipeline tool (SQI gate, denoising, HRV, inference, XAI, triage, audit)
      2. Adaptive test-time compute deliberation & PRM step verification
      3. Optional longitudinal comparison vs prior baseline recording
      4. Conditional draft EHR ServiceRequest & FHIR R4 Bundle for clinician sign-off
    """
    t0 = time.perf_counter()
    reasoning_log: List[Dict[str, object]] = []

    base = run_analysis_pipeline(
        raw_signal,
        sampling_rate_hz=sampling_rate_hz,
        predict_fn=predict_fn,
        window_length=window_length,
        decision_threshold=decision_threshold,
        include_xai=True,
        include_fhir=False,
    )
    reasoning_log.append(
        {
            "step": 1,
            "tool": "run_analysis_pipeline",
            "observation": (
                f"Initial call={base['result']} ({base['confidence']}%), "
                f"SQI={base['signal_quality']['composite_score']}, HR={base['heart_rate']}."  # type: ignore[index]
            ),
        }
    )

    sqi_score = float(base["signal_quality"]["composite_score"])  # type: ignore[index]
    r_peaks = int(base["hrv"]["r_peak_count"])  # type: ignore[index]
    delib = deliberate_on_ecg(
        raw_signal,
        sampling_rate_hz=sampling_rate_hz,
        predict_fn=predict_fn,
        sqi_score=sqi_score,
        r_peak_count=r_peaks,
        window_length=window_length,
        max_views=max_views,
        decision_threshold=decision_threshold,
    )
    reasoning_log.append(
        {
            "step": 2,
            "tool": "deliberate_on_ecg",
            "observation": (
                f"Mode={delib['compute_budget']['mode']} ({delib['compute_budget']['allocated_views']} views), "  # type: ignore[index]
                f"consensus={delib['consensus_label']} (p={delib['consensus_probability']}), "
                f"PRM reward={delib['prm_verification']['aggregate_reward']}."  # type: ignore[index]
            ),
        }
    )

    longitudinal = None
    if prior_analysis is not None:
        longitudinal = compare_longitudinal_ecgs(prior_analysis, base)
        reasoning_log.append(
            {
                "step": 3,
                "tool": "compare_longitudinal_ecgs",
                "observation": f"Trend={longitudinal['trend']} ({len(longitudinal['alerts'])} alerts).",  # type: ignore[arg-type]
            }
        )

    triage_tier = str(base["clinical_report"]["triage"]["tier"])  # type: ignore[index]
    ehr_draft = None
    fhir_bundle = None
    if triage_tier in {"priority_review", "clinician_review", "reacquire_signal"} or not delib["unanimous"]:
        ehr_draft = build_draft_service_request(
            triage_tier=triage_tier,
            reason_summary=f"Consensus={delib['consensus_label']}, PRM={delib['prm_verification']['aggregate_reward']}",  # type: ignore[index]
        )
        fhir_bundle = build_fhir_r4_bundle(base)
        reasoning_log.append(
            {
                "step": len(reasoning_log) + 1,
                "tool": "draft_ehr_trigger_and_fhir",
                "observation": f"Generated draft ServiceRequest (priority={ehr_draft['priority']}) and FHIR R4 Bundle.",
            }
        )

    return {
        "schema_version": "3.0.0",
        "agent_mode": delib["compute_budget"]["mode"],  # type: ignore[index]
        "final_consensus": delib["consensus_label"],
        "consensus_probability": delib["consensus_probability"],
        "prm_reward": delib["prm_verification"]["aggregate_reward"],  # type: ignore[index]
        "base_analysis": base,
        "deliberation": delib,
        "longitudinal_comparison": longitudinal,
        "draft_ehr_service_request": ehr_draft,
        "fhir_bundle": fhir_bundle,
        "reasoning_log": reasoning_log,
        "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "disclaimer": SAFETY_DISCLAIMER,
    }
