import io

import numpy as np
from flask import Flask

from cardiosense.agent import run_agentic_ecg_copilot
from cardiosense.generative import synthesize_ecg
from cardiosense.screening import build_draft_service_request, list_screening_pathways
from cardiosense.web import create_api_v3_blueprint


def test_screening_and_agentic_copilot():
    pathways = list_screening_pathways()
    assert len(pathways) >= 4
    sr = build_draft_service_request(triage_tier="priority_review", reason_summary="test")
    assert sr["resourceType"] == "ServiceRequest" and sr["status"] == "draft" and sr["priority"] == "urgent"

    sig = synthesize_ecg("normal_sinus", duration_s=4.0, sampling_rate_hz=360.0, seed=0)
    out = run_agentic_ecg_copilot(
        sig,
        sampling_rate_hz=360.0,
        predict_fn=lambda batch: np.full((batch.shape[0], 1), 0.54),
        prior_analysis={"heart_rate": 65, "uncertainty": {"probability_abnormal": 0.1}},
    )
    assert out["schema_version"] == "3.0.0"
    assert out["draft_ehr_service_request"] is not None
    assert out["longitudinal_comparison"] is not None
    assert len(out["reasoning_log"]) >= 4


def test_api_v3_endpoints():
    app = Flask(__name__)
    app.register_blueprint(
        create_api_v3_blueprint(
            predict_fn=lambda batch: np.full((batch.shape[0], 1), 0.52),
            window_length=400,
            sampling_rate_hz=360.0,
            decision_threshold=0.5,
        )
    )
    client = app.test_client()

    frontier = client.get("/api/v3/frontier").get_json()
    assert frontier["version"] == "3.0.0"
    assert "st_elevation_proxy" in frontier["synthesis_profiles"]

    syn = client.post("/api/v3/synthesize", json={"profile": "wide_qrs_proxy", "duration_s": 2.0, "sampling_rate_hz": 250.0})
    assert syn.status_code == 200
    samples = syn.get_json()["samples"]
    assert len(samples) == 500

    csv_bytes = ("MLII\n" + "\n".join(f"{v:.6f}" for v in samples)).encode("utf-8")
    rsn = client.post(
        "/api/v3/reason",
        data={"file": (io.BytesIO(csv_bytes), "synth.csv"), "sampling_rate_hz": "250"},
        content_type="multipart/form-data",
    )
    assert rsn.status_code == 200
    assert rsn.get_json()["schema_version"] == "3.0.0"

    cmp_res = client.post(
        "/api/v3/compare",
        json={"prior": {"heart_rate": 60}, "current": {"heart_rate": 95}},
    )
    assert cmp_res.status_code == 200
    assert cmp_res.get_json()["deltas"]["heart_rate_bpm_delta"] == 35.0
