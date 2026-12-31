import io

import numpy as np
import pytest
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

import app
from config import CardioSenseConfig


def csv_file(header, rows=500):
    lines = [header, *(str(i % 17) for i in range(rows))]
    return io.BytesIO(("\n".join(lines) + "\n").encode())


def test_utf8_bom_preserves_first_column_lead_selection():
    rows = [f"{i % 17},0" for i in range(500)]
    upload = io.BytesIO(("\ufeffMLII,other\n" + "\n".join(rows)).encode())
    prepared, error = app.preprocess(upload)
    assert prepared is not None, error


def test_normalized_lead_names_must_be_unambiguous():
    data = io.BytesIO(b"mlii, MLII \n1,2\n")
    _, error = app.preprocess(data)
    assert "Multiple columns" in error


def test_zero_byte_upload_reports_empty_csv():
    assert app.preprocess(io.BytesIO(b"")) == (None, "The CSV file is empty.")


@pytest.mark.parametrize("route", ["/analyze", "/api/analyze"])
def test_routes_analyze_the_uploaded_stream(route, monkeypatch):
    def analyze(stream):
        assert stream.read().startswith(b"MLII")
        return {"result": "Normal", "confidence": 70, "heart_rate": None}

    monkeypatch.setattr(app, "analyze_ecg", analyze)
    response = app.app.test_client().post(route, data={"file": (csv_file("MLII"), "ECG.CSV")})
    assert response.status_code == 200


@pytest.mark.parametrize("route, is_json", [("/analyze", False), ("/api/analyze", True)])
def test_oversize_upload_uses_requested_interface(monkeypatch, route, is_json):
    monkeypatch.setitem(app.app.config, "MAX_CONTENT_LENGTH", 128)
    response = app.app.test_client().post(route, data={"file": (csv_file("MLII"), "ecg.csv")})
    assert response.status_code == 413
    assert response.is_json == is_json
    assert b"upload limit" in response.data


def test_form_advertises_the_loaded_models_sample_requirement():
    response = app.app.test_client().get("/")
    assert f"at least {app.model.input_shape[1]} numeric samples".encode() in response.data
    assert b'for="ecg-file"' in response.data


def test_missing_heart_rate_has_no_numeric_unit(monkeypatch):
    monkeypatch.setattr(app, "analyze_ecg", lambda _: {"result": "Normal", "heart_rate": None})
    response = app.app.test_client().post("/analyze", data={"file": (csv_file("MLII"), "ecg.csv")})
    assert b"Unavailable" in response.data
    assert b"N/A BPM" not in response.data


@pytest.mark.parametrize("route", ["/analyze", "/api/analyze"])
def test_analysis_responses_disable_storage(route):
    response = app.app.test_client().post(route)
    assert response.cache_control.no_store


def test_internal_plot_error_is_not_reported_as_invalid_csv(monkeypatch):
    def broken_plot(*args):
        raise ValueError("private renderer detail")

    monkeypatch.setattr(app, "render_ecg_plot", broken_plot)
    response = app.app.test_client().post("/api/analyze", data={"file": (csv_file("MLII"), "ecg.csv")})
    assert response.status_code == 500
    assert b"private renderer detail" not in response.data


@pytest.mark.parametrize("route", ["/analyze", "/api/analyze"])
def test_multiple_uploads_are_rejected_instead_of_discarding_one(route, monkeypatch):
    def unexpected_analysis(_):
        pytest.fail("Ambiguous uploads must not reach analysis")

    monkeypatch.setattr(app, "analyze_ecg", unexpected_analysis)
    response = app.app.test_client().post(
        route,
        data={"file": [(csv_file("MLII"), "first.csv"), (csv_file("MLII"), "second.csv")]},
    )
    assert response.status_code == 400
    assert b"Upload one ECG recording at a time" in response.data


@pytest.mark.parametrize("route", ["/analyze", "/api/analyze"])
def test_non_csv_attachment_is_rejected_before_analysis(monkeypatch, route):
    monkeypatch.setattr(app, "analyze_ecg", lambda _: pytest.fail("Must validate extension before inference"))
    response = app.app.test_client().post(route, data={"file": (csv_file("MLII"), "example.txt")})
    assert response.status_code == 400
    assert b"Only CSV files are accepted" in response.data


def test_web_errors_are_labeled_as_alerts():
    response = app.app.test_client().post("/analyze")
    assert b'role="alert"' in response.data


def test_result_region_and_waveform_have_accessible_labels(monkeypatch):
    result = {"result": "Normal", "heart_rate": None, "plot": "data:image/png;base64,AA"}
    monkeypatch.setattr(app, "analyze_ecg", lambda _: result)
    response = app.app.test_client().post("/analyze", data={"file": (csv_file("MLII"), "demo.csv")})
    assert b'aria-labelledby="analysis-heading"' in response.data
    assert b'alt="Plot of the first 500 ECG samples' in response.data


@pytest.mark.parametrize("limit, label", [(10485760, "10 MB"), (5242880, "5 MB"), (2621440, "2.5 MB")])
@pytest.mark.parametrize("route", ["/analyze", "/api/analyze"])
def test_oversize_message_states_the_configured_limit(monkeypatch, route, limit, label):
    monkeypatch.setattr(app, "DEFAULT_CONFIG", CardioSenseConfig(max_upload_bytes=limit))
    monkeypatch.setitem(app.app.config, "MAX_CONTENT_LENGTH", 128)
    response = app.app.test_client().post(route, data={"file": (csv_file("MLII"), "ecg.csv")})
    assert response.status_code == 413
    assert f"File exceeds the {label} upload limit." in response.get_data(as_text=True)


@pytest.mark.parametrize("method, status", [("GET", 200), ("POST", 400)])
def test_form_states_the_configured_limit(monkeypatch, method, status):
    monkeypatch.setattr(app, "DEFAULT_CONFIG", CardioSenseConfig(max_upload_bytes=2621440))
    response = app.app.test_client().open("/" if method == "GET" else "/analyze", method=method)
    assert response.status_code == status
    assert b"Maximum request size: 2.5 MB." in response.data


@pytest.mark.parametrize("function, error, status", [
    ("single_csv_upload", BadRequest(), 400),
    ("single_csv_upload", RequestEntityTooLarge(), 413),
    ("analyze_ecg", ValueError("invalid"), 400),
    ("analyze_ecg", RuntimeError("failure"), 500),
])
def test_error_pages_state_the_configured_limit(monkeypatch, function, error, status):
    def fail(_):
        raise error

    monkeypatch.setattr(app, function, fail)
    monkeypatch.setattr(app, "DEFAULT_CONFIG", CardioSenseConfig(max_upload_bytes=2621440))
    response = app.app.test_client().post("/analyze", data={"file": (csv_file("MLII"), "ecg.csv")})
    assert response.status_code == status
    assert b"Maximum request size: 2.5 MB." in response.data


def test_result_page_describes_the_configured_window_and_limit(monkeypatch):
    result = {"result": "Normal", "heart_rate": None, "plot": "data:image/png;base64,AA"}
    monkeypatch.setattr(app, "analyze_ecg", lambda _: result)
    monkeypatch.setattr(
        app, "DEFAULT_CONFIG", CardioSenseConfig(max_upload_bytes=2621440, plot_window_samples=300))
    response = app.app.test_client().post("/analyze", data={"file": (csv_file("MLII"), "ecg.csv")})
    assert response.status_code == 200
    assert b"Maximum request size: 2.5 MB." in response.data
    assert b'alt="Plot of the first 300 ECG samples or fewer' in response.data
