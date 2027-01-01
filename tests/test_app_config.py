"""Tests for wiring CardioSenseConfig limits and labels into Flask routes."""

import io

import app
from config import CardioSenseConfig


def _csv_bytes():
    lines = ["MLII", *(str(i % 17) for i in range(500))]
    return io.BytesIO(("\n".join(lines) + "\n").encode())


def test_format_upload_limit_units():
    assert app._format_upload_limit(10 * 1024 * 1024) == "10 MB"
    assert app._format_upload_limit(512 * 1024) == "512 KB"
    assert app._format_upload_limit(128) == "128 bytes"


def test_home_and_plot_alt_reflect_configured_limits(monkeypatch):
    custom = CardioSenseConfig(max_upload_bytes=2 * 1024 * 1024, plot_window_samples=300)
    monkeypatch.setattr(app, "CONFIG", custom)
    monkeypatch.setitem(app.app.config, "MAX_CONTENT_LENGTH", custom.max_upload_bytes)
    monkeypatch.setattr(
        app,
        "analyze_ecg",
        lambda _: {"result": "Normal", "confidence": 80, "heart_rate": 72, "advice": "ok", "plot": "data:image/png;base64,AA"},
    )

    home = app.app.test_client().get("/")
    assert home.status_code == 200
    assert b"Maximum request size: 2 MB." in home.data

    analyzed = app.app.test_client().post("/analyze", data={"file": (_csv_bytes(), "demo.csv")})
    assert analyzed.status_code == 200
    assert b"Plot of the first 300 ECG samples" in analyzed.data


def test_oversize_error_reports_active_content_length(monkeypatch):
    monkeypatch.setitem(app.app.config, "MAX_CONTENT_LENGTH", 128)
    response = app.app.test_client().post("/api/analyze", data={"file": (_csv_bytes(), "ecg.csv")})
    assert response.status_code == 413
    assert response.get_json()["error"] == "File exceeds the 128 bytes upload limit."
