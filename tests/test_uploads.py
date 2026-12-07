import io

import numpy as np
import pytest

import app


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
