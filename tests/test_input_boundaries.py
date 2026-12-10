import io
import pytest
from ecg_csv import read_samples

def test_utf16_csv_has_actionable_encoding_error():
    with pytest.raises(ValueError, match="UTF-16"):
        read_samples(io.BytesIO("MLII\n1\n2".encode("utf-16")))

def test_binary_header_cannot_select_a_fallback_signal():
    with pytest.raises(ValueError, match="NUL"):
        read_samples(io.BytesIO(b"bad\x00,MLII\n0,1\n"))

def test_unnamed_fallback_column_is_not_treated_as_an_ecg_lead():
    with pytest.raises(ValueError, match="named header"):
        read_samples(io.BytesIO(b"time,\n0,1\n"))

