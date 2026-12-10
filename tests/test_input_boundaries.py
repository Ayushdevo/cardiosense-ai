import io
import pytest
from ecg_csv import read_samples

def test_utf16_csv_has_actionable_encoding_error():
    with pytest.raises(ValueError, match="UTF-16"):
        read_samples(io.BytesIO("MLII\n1\n2".encode("utf-16")))

