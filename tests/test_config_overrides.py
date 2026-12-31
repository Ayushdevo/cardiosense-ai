"""Environment overrides must reach every consumer of DEFAULT_CONFIG.

DEFAULT_CONFIG is built when config is first imported and other modules copy
values from it, so each environment is checked in a fresh interpreter. A stub
replaces TensorFlow there to avoid loading the real CNN.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

REPOSITORY = Path(__file__).resolve().parents[1]

PROBE = r"""
import contextlib, io, json, re, runpy, sys
from types import SimpleNamespace

hidden_devices = []
model = SimpleNamespace(input_shape=(None, 400, 1), predict=lambda *args, **kwargs: [[0.7]])
sys.modules["tensorflow"] = SimpleNamespace(
    config=SimpleNamespace(set_visible_devices=lambda devices, kind: hidden_devices.append(kind)),
    keras=SimpleNamespace(models=SimpleNamespace(load_model=lambda *args, **kwargs: model)),
)

import flask
from matplotlib.axes import Axes

import app, config, ecg_csv
from scripts import check_ecg_csv, generate_demo_csv

plotted = []
draw = Axes.plot
def record_plot(axis, *args, **kwargs):
    plotted.append(len(args[0]))
    return draw(axis, *args, **kwargs)
Axes.plot = record_plot

# One pulse every 250 samples: 60 BPM at 250 Hz, 86 BPM at 360 Hz.
recording = ("MLII\n" + "\n".join("1" if i % 250 == 125 else "0" for i in range(1000))).encode()
client = app.app.test_client()
def upload(route, content):
    return client.post(route, data={"file": (io.BytesIO(content), "ecg.csv")})

page = upload("/analyze", recording).get_data(as_text=True)
analysis = upload("/api/analyze", recording).get_json()
oversize = upload("/api/analyze", bytes(config.DEFAULT_CONFIG.max_upload_bytes))

with open("recording.csv", "wb") as handle:
    handle.write(recording)
with contextlib.redirect_stdout(io.StringIO()) as report:
    check_ecg_csv.main(["recording.csv", "--json"])

server = {}
flask.Flask.run = lambda self, **kwargs: server.update(kwargs)
runpy.run_path(app.__file__, run_name="__main__")

print(json.dumps({
    "csv_max_samples": ecg_csv.MAX_SAMPLES,
    "demo_max_samples": generate_demo_csv.MAX_SAMPLES,
    "check_sampling_rate": json.loads(report.getvalue())["sampling_rate_hz"],
    "max_content_length": app.app.config["MAX_CONTENT_LENGTH"],
    "gpu_hidden": bool(hidden_devices),
    "result": analysis["result"],
    "heart_rate": analysis["heart_rate"],
    "plotted_samples": plotted[0],
    "help": re.search(r"Maximum request size: [^<]*", page).group(),
    "alt": re.search(r'alt="([^"]*)"', page).group(1),
    "oversize": [oversize.status_code, oversize.get_json()["error"]],
    "server": server,
}))
"""


def probe(tmp_path, **overrides):
    environment = {**os.environ, "PYTHONPATH": str(REPOSITORY), **overrides}
    result = subprocess.run([sys.executable, "-c", PROBE],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_environment_overrides_reach_every_consumer(tmp_path):
    assert probe(
        tmp_path,
        CARDIOSENSE_SAMPLING_RATE_HZ="250",
        CARDIOSENSE_MAX_SAMPLES="1000",
        CARDIOSENSE_DECISION_THRESHOLD="0.75",
        CARDIOSENSE_FORCE_CPU="false",
        CARDIOSENSE_MAX_UPLOAD_BYTES="5242880",
        CARDIOSENSE_PLOT_WINDOW_SAMPLES="300",
        CARDIOSENSE_HOST="127.0.0.1",
        PORT="9000",
    ) == {
        "csv_max_samples": 1000,
        "demo_max_samples": 1000,
        "check_sampling_rate": 250.0,
        "max_content_length": 5242880,
        "gpu_hidden": False,
        "result": "Normal",
        "heart_rate": 60,
        "plotted_samples": 300,
        "help": "Maximum request size: 5 MB.",
        "alt": "Plot of the first 300 ECG samples or fewer if the recording is shorter",
        "oversize": [413, "File exceeds the 5 MB upload limit."],
        "server": {"host": "127.0.0.1", "port": 9000, "debug": False},
    }


def test_behavior_without_overrides_is_unchanged(tmp_path):
    assert probe(tmp_path) == {
        "csv_max_samples": 216000,
        "demo_max_samples": 216000,
        "check_sampling_rate": 360.0,
        "max_content_length": 10485760,
        "gpu_hidden": True,
        "result": "Abnormal",
        "heart_rate": 86,
        "plotted_samples": 500,
        "help": "Maximum request size: 10 MB.",
        "alt": "Plot of the first 500 ECG samples or fewer if the recording is shorter",
        "oversize": [413, "File exceeds the 10 MB upload limit."],
        "server": {"host": "0.0.0.0", "port": 8000, "debug": False},
    }
