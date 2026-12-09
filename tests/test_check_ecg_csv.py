import pytest

from scripts.check_ecg_csv import main
from scripts.generate_demo_csv import write_demo


def test_synthetic_file_passes_local_format_validation(tmp_path, capsys):
    demo = tmp_path / "demo.csv"
    write_demo(demo, 400)
    assert main([str(demo)]) == 0
    assert "400 numeric ECG samples. No model was run." in capsys.readouterr().out


@pytest.mark.parametrize(("rows", "error"), [("1\n", "need at least 2"), ("1\n1\n", "same value")])
def test_bad_demo_file_has_an_actionable_local_error(tmp_path, capsys, rows, error):
    path = tmp_path / "bad.csv"
    path.write_text("MLII\n" + rows)
    with pytest.raises(SystemExit, match="2"):
        main([str(path), "--min-samples", "2"])
    assert error in capsys.readouterr().err
