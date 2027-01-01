"""Tests for JSON summary reporting in scripts.check_ecg_csv."""

import json
import math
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


def test_check_ecg_csv_large_finite_samples_do_not_overflow(tmp_path, capsys):
    recording = tmp_path / "large.csv"
    lines = ["MLII", *(("1e200" if i % 2 == 0 else "-1e200") for i in range(400))]
    recording.write_text("\n".join(lines) + "\n", encoding="utf-8")

    exit_code = check_ecg_csv.main([str(recording), "--json"])
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert math.isfinite(payload["mean"])
    assert math.isfinite(payload["std"])
    assert payload["mean"] == 0.0
    assert math.isclose(payload["std"], 1e200, rel_tol=1e-9)


def test_inspect_samples_all_zero_has_finite_zero_stats():
    stats = check_ecg_csv.inspect_samples([0.0] * 10, 10, 360.0)
    assert stats["mean"] == 0.0
    assert stats["std"] == 0.0
    assert stats["window_has_variation"] is False


def test_check_ecg_csv_rejects_invalid_sampling_rate(tmp_path):
    demo = tmp_path / "demo.csv"
    write_demo(demo, 400)

    with pytest.raises(SystemExit):
        check_ecg_csv.main([str(demo), "--sampling-rate", "0"])
