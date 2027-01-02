import numpy as np

from cardiosense.pipeline import batch_analyze_directory, reflect_on_analysis, run_analysis_pipeline


def _synthetic_ecg(fs=360.0, seconds=4.0):
    n = int(fs * seconds)
    t = np.arange(n) / fs
    x = 0.01 * np.sin(2 * np.pi * 1.0 * t)
    for c in np.arange(0.3, seconds - 0.2, 0.8):
        x += np.exp(-((t - c) / 0.012) ** 2) + 0.2 * np.exp(-((t - (c + 0.25)) / 0.04) ** 2)
    return x


def test_full_pipeline_and_reflection(tmp_path):
    sig = _synthetic_ecg()

    def dummy_predict(batch):
        return np.full((batch.shape[0], 1), 0.12)

    out = run_analysis_pipeline(
        sig,
        sampling_rate_hz=360.0,
        predict_fn=dummy_predict,
        include_xai=True,
        include_fhir=True,
    )
    assert out["result"] == "Normal"
    assert out["schema_version"] == "2.0.0"
    assert len(out["pipeline_trace"]) >= 7
    assert "fhir_bundle" in out
    assert "attribution" in out["explainability"]

    flags = reflect_on_analysis(
        result="Normal",
        probability_abnormal=0.05,
        sqi_score=0.2,
        heart_rate_bpm=240,
        r_peak_count=1,
        conformal_set_size=2,
    )
    assert len(flags) == 4

    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("MLII\n" + "\n".join(f"{v:.6f}" for v in sig), encoding="utf-8")
    batch = batch_analyze_directory(tmp_path, predict_fn=dummy_predict, sampling_rate_hz=360.0)
    assert len(batch) == 1 and batch[0]["status"] == "ok"
