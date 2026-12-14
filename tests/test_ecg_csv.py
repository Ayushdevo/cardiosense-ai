import io

import pytest

from ecg_csv import read_samples


@pytest.mark.parametrize("row", ["12,2,99", "12", ""])
def test_ragged_records_are_never_reinterpreted_as_an_index(row):
    with pytest.raises(ValueError, match="same number of fields"):
        read_samples(io.BytesIO(f"time,MLII\n{row}\n0,2\n".encode()))


def test_duplicate_exact_lead_headers_are_not_silently_renamed():
    with pytest.raises(ValueError, match="Multiple columns"):
        read_samples(io.BytesIO(b"MLII,MLII\n1,2\n"))


def test_legacy_header_and_quoted_separator(tmp_path):
    path = tmp_path / "legacy.csv"
    path.write_bytes(b"\xef\xbb\xbf 'MLII' ,description\r\n42.5,\"caf\xe9, filtered\"\r\n")
    assert read_samples(path) == [42.5]


def test_unbalanced_quotes_are_rejected():
    with pytest.raises(ValueError, match="separators and quoting"):
        read_samples(io.BytesIO(b'channel\n"12\n'))


def test_header_without_samples_is_empty():
    with pytest.raises(ValueError, match="CSV file is empty"):
        read_samples(io.BytesIO(b"MLII\n"))


def test_fallback_and_stream_ownership():
    upload = io.BytesIO(b"time,signal\n1,20\n2,21\n")
    assert read_samples(upload) == [20, 21]
    assert not upload.closed


def test_bom_before_quoted_header_does_not_change_lead_selection():
    upload = io.BytesIO(b'\xef\xbb\xbf"MLII",description\r\n42.5,unused\r\n')
    assert read_samples(upload) == [42.5]


@pytest.mark.parametrize("sample", ["NaN", "inf", "-Infinity", "1e9999"])
def test_nonfinite_values_are_rejected_by_parser(sample):
    with pytest.raises(ValueError, match="numeric and finite"):
        read_samples(io.BytesIO(f"MLII\n{sample}\n".encode()))


@pytest.mark.parametrize("header", [",", " , ", '""'])
def test_entirely_unnamed_header_is_rejected(header):
    with pytest.raises(ValueError, match="named header"):
        read_samples(io.BytesIO(f"{header}\n1,2\n".encode()))


@pytest.mark.parametrize("header", ["0.125", "0,-0.125", ",1e3"])
def test_headerless_recordings_cannot_silently_drop_the_first_sample(header):
    with pytest.raises(ValueError, match="not a row of samples"):
        read_samples(io.BytesIO(f"{header}\n1,2\n".encode()))


def test_named_signal_after_metadata_is_selected():
    assert read_samples(io.BytesIO(b"time,notes,amplitude\n0,ok,4.2\n")) == [4.2]


def test_two_named_signals_require_an_explicit_single_lead():
    with pytest.raises(ValueError, match="Multiple labeled signal"):
        read_samples(io.BytesIO(b"signal,amplitude\n0,4.2\n"))
    assert read_samples(io.BytesIO(b"signal,MLII,amplitude\n0,4.2,5\n")) == [4.2]


def test_named_non_index_column_can_precede_a_time_column():
    assert read_samples(io.BytesIO(b"channel,time\n4.2,0\n5.1,1\n")) == [4.2, 5.1]


@pytest.mark.parametrize(("header", "rows"), [
    ("sample,channel,quality", "0,4.2,good\n1,5.1,good\n"),
    ("lead a,lead b,timestamp", "4.2,5.1,0\n"),
])
def test_unknown_leads_need_one_unambiguous_signal_column(header, rows):
    with pytest.raises(ValueError, match="Name the ECG lead column"):
        read_samples(io.BytesIO(f"{header}\n{rows}".encode()))


@pytest.mark.parametrize(("header", "rows"), [
    ("time", "0\n1\n"),
    ("sample,timestamp", "0,1000\n1,1005\n"),
])
def test_timing_only_csv_cannot_be_analyzed_as_an_ecg(header, rows):
    with pytest.raises(ValueError, match="No ECG lead column"):
        read_samples(io.BytesIO(f"{header}\n{rows}".encode()))
