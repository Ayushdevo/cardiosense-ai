import pytest

from ecg_csv import read_samples
from ecg_processing import prepare_signal
from scripts.generate_demo_csv import write_demo


def test_demo_is_nonconstant_and_accepted_by_preprocessing(tmp_path):
    path = tmp_path / "demo.csv"
    write_demo(path, 1080)
    data = read_samples(path)
    assert len(data) == 1080
    segment, _ = prepare_signal(data, 400)
    assert segment.shape == (1, 400, 1)


def test_demo_does_not_overwrite_a_recording(tmp_path):
    path = tmp_path / "recording.csv"
    path.write_text("existing")
    with pytest.raises(FileExistsError):
        write_demo(path, 400)
    assert path.read_text() == "existing"
