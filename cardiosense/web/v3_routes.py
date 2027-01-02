"""Flask Blueprint exposing CardioSense AI v3 frontier reasoning & synthesis endpoints."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import numpy as np
from flask import Blueprint, jsonify, request

from cardiosense.agent import run_agentic_ecg_copilot
from cardiosense.clinical import SAFETY_DISCLAIMER
from cardiosense.generative import MORPHOLOGY_PROFILES, synthesize_ecg
from cardiosense.reasoning import compare_longitudinal_ecgs
from cardiosense.screening import list_screening_pathways
from ecg_csv import read_samples

logger = logging.getLogger(__name__)


def create_api_v3_blueprint(
    *,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    window_length: int,
    sampling_rate_hz: float,
    decision_threshold: float,
) -> Blueprint:
    """Create /api/v3 blueprint for deliberative reasoning, synthesis, and screening metadata."""
    bp = Blueprint("cardiosense_api_v3", __name__, url_prefix="/api/v3")

    @bp.get("/frontier")
    def frontier_overview():
        return jsonify(
            {
                "version": "3.0.0",
                "frontier_pillars": [
                    "test_time_compute_deliberation",
                    "process_reward_step_verification",
                    "mamba2_ssd_xlstm_gqa_mla_references",
                    "conditional_flow_matching_and_ddim_diffusion",
                    "longitudinal_ecg_trajectory_comparison",
                    "agentic_tool_calling_copilot",
                    "zero_click_draft_fhir_service_request",
                ],
                "synthesis_profiles": sorted(MORPHOLOGY_PROFILES.keys()),
                "screening_pathways": list_screening_pathways(),
                "disclaimer": SAFETY_DISCLAIMER,
            }
        )

    @bp.post("/synthesize")
    def synthesize():
        body = request.get_json(silent=True) or {}
        profile = str(body.get("profile", "normal_sinus"))
        duration_s = float(body.get("duration_s", 4.0))
        fs = float(body.get("sampling_rate_hz", sampling_rate_hz))
        if not (1.0 <= duration_s <= 20.0) or not (50.0 <= fs <= 1000.0):
            return jsonify({"error": "duration_s must be in [1, 20] and sampling_rate_hz in [50, 1000]"}), 400
        try:
            sig = synthesize_ecg(profile=profile, duration_s=duration_s, sampling_rate_hz=fs, seed=int(body.get("seed", 0)))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(
            {
                "profile": profile,
                "sampling_rate_hz": fs,
                "sample_count": int(sig.size),
                "samples": np.round(sig, 5).tolist(),
                "disclaimer": "Strictly synthetic educational waveform.",
            }
        )

    @bp.post("/compare")
    def compare():
        body = request.get_json(silent=True) or {}
        prior = body.get("prior")
        current = body.get("current")
        if not isinstance(prior, dict) or not isinstance(current, dict):
            return jsonify({"error": "Provide JSON objects for 'prior' and 'current' analyses."}), 400
        return jsonify(compare_longitudinal_ecgs(prior, current))

    @bp.post("/reason")
    def reason():
        files = request.files.getlist("file")
        uploaded = next(iter(files), None)
        if uploaded is None or not uploaded.filename or Path(uploaded.filename).suffix.lower() != ".csv":
            return jsonify({"error": "Upload one ECG CSV file as 'file'."}), 400
        try:
            samples = np.asarray(read_samples(uploaded.stream), dtype=np.float64)
            fs_raw = request.form.get("sampling_rate_hz")
            fs = float(fs_raw) if fs_raw else sampling_rate_hz
            out = run_agentic_ecg_copilot(
                samples,
                sampling_rate_hz=fs,
                predict_fn=predict_fn,
                window_length=window_length,
                decision_threshold=decision_threshold,
            )
            return jsonify(out)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Agentic v3 reasoning failed")
            return jsonify({"error": "Agentic ECG reasoning failed."}), 500

    return bp
