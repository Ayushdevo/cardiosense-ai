import numpy as np
import pytest

from cardiosense.signal.pipeline import DenoiseConfig, PRESETS, get_preset, run_denoise_pipeline


def test_presets_lookup_and_error():
    assert "diagnostic" in PRESETS
    assert "wearable" in PRESETS
    assert get_preset("Wearable").name == "wearable"
    with pytest.raises(ValueError):
        get_preset("unknown_preset")


def test_run_denoise_pipeline_diagnostic_and_wearable():
    fs = 360.0
    t = np.arange(720) / fs
    sig = np.sin(2 * np.pi * 8.0 * t) + 0.5 * np.sin(2 * np.pi * 50.0 * t) + 0.4 * np.sin(2 * np.pi * 0.1 * t)
    out, steps = run_denoise_pipeline(sig, fs, "diagnostic")
    assert out.shape == sig.shape
    assert any("butter_bandpass" in s for s in steps)
    assert any("notch" in s for s in steps)

    out_w, steps_w = run_denoise_pipeline(sig, fs, "wearable")
    assert out_w.shape == sig.shape
    assert len(steps_w) >= 4
    cfg = DenoiseConfig(name="custom", notch_hz=None)
    assert cfg.to_dict()["name"] == "custom"
