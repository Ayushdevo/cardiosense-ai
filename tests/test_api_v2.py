import io

import numpy as np
from flask import Flask

from cardiosense.web import DASHBOARD_HTML, create_api_v2_blueprint


def _make_client():
    app = Flask(__name__)
    app.register_blueprint(
        create_api_v2_blueprint(
            predict_fn=lambda batch: np.full((batch.shape[0], 1), 0.88),
            window_length=400,
            sampling_rate_hz=360.0,
            decision_threshold=0.5,
        )
    )

    @app.get("/dashboard")
    def _dash():
        return DASHBOARD_HTML

    return app.test_client()


def _csv_bytes():
    t = np.arange(1080) / 360.0
    x = 0.02 * np.sin(2 * np.pi * t)
    for c in np.arange(0.3, 2.8, 0.8):
        x += np.exp(-((t - c) / 0.012) ** 2)
    text = "MLII\n" + "\n".join(f"{v:.6f}" for v in x)
    return text.encode("utf-8")


def test_api_v2_meta_and_dashboard():
    client = _make_client()
    assert client.get("/dashboard").status_code == 200
    caps = client.get("/api/v2/capabilities").get_json()
    assert caps["version"] == "2.0.0"
    assert client.get("/api/v2/models").get_json()["count"] >= 5
    assert "CardioSense AI" in client.get("/api/v2/model-card").get_json()["model_name"]
    assert client.get("/api/v2/metrics").get_json()["telemetry"]["count"] == 0


def test_api_v2_analyze_quality_and_fhir():
    client = _make_client()
    q_res = client.post(
        "/api/v2/quality",
        data={"file": (io.BytesIO(_csv_bytes()), "demo.csv")},
        content_type="multipart/form-data",
    )
    assert q_res.status_code == 200
    assert "composite_score" in q_res.get_json()

    a_res = client.post(
        "/api/v2/analyze",
        data={"file": (io.BytesIO(_csv_bytes()), "demo.csv"), "include_xai": "true", "include_fhir": "true"},
        content_type="multipart/form-data",
    )
    assert a_res.status_code == 200
    data = a_res.get_json()
    assert data["result"] == "Abnormal"
    assert "fhir_bundle" in data
    assert data["explainability"]["overlay_plot"].startswith("data:image/png;base64,")

    f_res = client.post(
        "/api/v2/fhir",
        data={"file": (io.BytesIO(_csv_bytes()), "demo.csv")},
        content_type="multipart/form-data",
    )
    assert f_res.status_code == 200
    assert f_res.get_json()["resourceType"] == "Bundle"
    assert client.get("/api/v2/metrics").get_json()["telemetry"]["count"] == 1
