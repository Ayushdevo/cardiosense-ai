"""Tests for JSON summary reporting in scripts.check_ecg_csv."""

import json
import pytest

from scripts import check_ecg_csv
from scripts.generate_demo_csv import write_demo


def test_check_ecg_csv_json_output(tmp_path, capsys):
    demo = tmp_path / "demo.csv"
    write_demo(demo, 720)

    exit_code = check_ecg_csv.main([str(demo), "--sampling-rate", "360", "--json"])
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["samples"] == 720
    assert payload["sampling_rate_hz"] == 360.0
    assert payload["duration_seconds"] == 2.0
    assert payload["window_has_variation"] is True
    assert payload["model_run"] is False
    assert payload["min"] < payload["max"]
    assert payload["std"] > 0


def test_check_ecg_csv_rejects_invalid_sampling_rate(tmp_path):
    demo = tmp_path / "demo.csv"
    write_demo(demo, 400)

    with pytest.raises(SystemExit):
        check_ecg_csv.main([str(demo), "--sampling-rate", "0"])
