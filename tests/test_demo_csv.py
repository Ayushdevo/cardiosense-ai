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


@pytest.mark.parametrize("samples", [-1, 399, 216001, True, 500.5])
def test_invalid_demo_size_does_not_create_a_file(tmp_path, samples):
    path = tmp_path / "invalid.csv"
    with pytest.raises(ValueError, match="Sample count"):
        write_demo(path, samples)
    assert not path.exists()
