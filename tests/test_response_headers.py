import app


def test_upload_page_cannot_be_framed_or_mime_sniffed():
    response = app.app.test_client().get("/")
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
