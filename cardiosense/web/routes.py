"""Flask Blueprint implementing CardioSense AI v2 REST API endpoints."""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Callable

import numpy as np
from flask import Blueprint, jsonify, request

from cardiosense import __version__
from cardiosense.clinical import SAFETY_DISCLAIMER, build_fhir_r4_bundle
from cardiosense.models import list_models
from cardiosense.monitoring import (
    TelemetryBuffer,
    build_model_card_data,
    evaluate_operational_alerts,
)
from cardiosense.pipeline import run_analysis_pipeline
from cardiosense.quality import assess_signal_quality
from cardiosense.xai import render_attribution_overlay
from ecg_csv import read_samples

logger = logging.getLogger(__name__)


def _pil_to_data_uri(img) -> str:
    buf = io.BytesIO()
    img.convert("RGBA").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def create_api_v2_blueprint(
    *,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    window_length: int,
    sampling_rate_hz: float,
    decision_threshold: float,
    telemetry: TelemetryBuffer | None = None,
) -> Blueprint:
    """Create a modular v2 API blueprint bound to the active inference callable."""
    bp = Blueprint("cardiosense_api_v2", __name__, url_prefix="/api/v2")
    buffer = telemetry or TelemetryBuffer(maxlen=500)

    def _extract_csv_samples():
        files = request.files.getlist("file")
        if len(files) > 1:
            return None, ("Upload one ECG recording at a time.", 400)
        uploaded = next(iter(files), None)
        if uploaded is None or not uploaded.filename:
            return None, ("No CSV file uploaded.", 400)
        if Path(uploaded.filename).suffix.lower() != ".csv":
            return None, ("Only CSV files are accepted.", 400)
        try:
            samples = np.asarray(read_samples(uploaded.stream), dtype=np.float64)
        except ValueError as exc:
            return None, (str(exc), 400)
        except Exception:
            logger.exception("Failed to parse ECG CSV upload for v2 API")
            return None, ("Unable to read ECG CSV.", 400)
        return samples, None

    @bp.get("/capabilities")
    def capabilities():
        return jsonify(
            {
                "name": "CardioSense AI",
                "version": __version__,
                "window_length": window_length,
                "sampling_rate_hz": sampling_rate_hz,
                "features": [
                    "signal_denoising_presets",
                    "signal_quality_index",
                    "pan_tompkins_qrs_detection",
                    "hrv_time_freq_nonlinear",
                    "morphology_interval_heuristics",
                    "explainability_occlusion_1d",
                    "conformal_uncertainty_proxy",
                    "grounded_clinical_report",
                    "hl7_fhir_r4_bundle",
                    "phi_free_audit_trail",
                    "ssm_transformer_moe_lora_registry",
                ],
                "disclaimer": SAFETY_DISCLAIMER,
            }
        )

    @bp.get("/models")
    def models():
        return jsonify({"count": len(list_models()), "models": list_models()})

    @bp.get("/model-card")
    def model_card():
        return jsonify(build_model_card_data())

    @bp.get("/metrics")
    def metrics():
        snap = buffer.snapshot()
        return jsonify({"telemetry": snap, "alerts": evaluate_operational_alerts(snap)})

    @bp.post("/quality")
    def quality():
        samples, err = _extract_csv_samples()
        if err is not None:
            return jsonify({"error": err[0]}), err[1]
        fs_raw = request.form.get("sampling_rate_hz")
        try:
            fs = float(fs_raw) if fs_raw else sampling_rate_hz
            report = assess_signal_quality(samples, fs)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(report.to_dict())

    @bp.post("/analyze")
    def analyze_v2():
        samples, err = _extract_csv_samples()
        if err is not None:
            return jsonify({"error": err[0]}), err[1]
        preset = request.form.get("denoise_preset", "diagnostic")
        include_xai = request.form.get("include_xai", "true").lower() in {"1", "true", "yes"}
        include_fhir = request.form.get("include_fhir", "false").lower() in {"1", "true", "yes"}
        fs_raw = request.form.get("sampling_rate_hz")
        try:
            fs = float(fs_raw) if fs_raw else sampling_rate_hz
            payload = run_analysis_pipeline(
                samples,
                sampling_rate_hz=fs,
                predict_fn=predict_fn,
                window_length=window_length,
                decision_threshold=decision_threshold,
                denoise_preset=preset,
                include_xai=include_xai,
                include_fhir=include_fhir,
            )
            if include_xai and payload.get("explainability"):
                xai = payload["explainability"]
                attr = np.asarray(xai["attribution"], dtype=np.float64)  # type: ignore[index]
                overlay = render_attribution_overlay(samples[:window_length], attr)
                xai["overlay_plot"] = _pil_to_data_uri(overlay)  # type: ignore[index]
            buffer.record(
                result=str(payload["result"]),
                probability_abnormal=float(payload["uncertainty"]["probability_abnormal"]),  # type: ignore[index]
                sqi_score=float(payload["signal_quality"]["composite_score"]),  # type: ignore[index]
                latency_ms=float(payload["total_latency_ms"]),  # type: ignore[arg-type]
                deferred=bool(payload["uncertainty"]["deferral_policy"]["defer"]),  # type: ignore[index]
                heart_rate_bpm=payload["heart_rate"] if isinstance(payload["heart_rate"], int) else None,
            )
            return jsonify(payload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("CardioSense v2 analysis failed")
            return jsonify({"error": "ECG v2 analysis failed."}), 500

    @bp.post("/fhir")
    def fhir_export():
        samples, err = _extract_csv_samples()
        if err is not None:
            return jsonify({"error": err[0]}), err[1]
        try:
            payload = run_analysis_pipeline(
                samples,
                sampling_rate_hz=sampling_rate_hz,
                predict_fn=predict_fn,
                window_length=window_length,
                decision_threshold=decision_threshold,
                include_xai=False,
                include_fhir=False,
            )
            return jsonify(build_fhir_r4_bundle(payload))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("FHIR export failed")
            return jsonify({"error": "FHIR export failed."}), 500

    return bp
