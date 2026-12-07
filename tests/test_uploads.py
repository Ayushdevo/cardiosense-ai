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
