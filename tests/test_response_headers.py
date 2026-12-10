import app


def test_upload_page_cannot_be_framed_or_mime_sniffed():
    response = app.app.test_client().get("/")
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_framework_bad_requests_keep_api_json_contract(monkeypatch):
    from werkzeug.exceptions import BadRequest
    def fail(_):
        raise BadRequest("private parsing detail")
    monkeypatch.setattr(app, "single_csv_upload", fail)
    response = app.app.test_client().post("/api/analyze")
    assert response.status_code == 400
    assert response.is_json
    assert "private" not in response.get_data(as_text=True)
