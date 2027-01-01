"""Tests for centralized CardioSenseConfig and environment overrides."""

import pytest

from config import CardioSenseConfig, DEFAULT_CONFIG, load_config


def test_default_config_values():
    assert DEFAULT_CONFIG.sampling_rate_hz == 360.0
    assert DEFAULT_CONFIG.min_samples == 400
    assert DEFAULT_CONFIG.max_samples == 216000
    assert DEFAULT_CONFIG.max_upload_mb == 10.0
    assert DEFAULT_CONFIG.plot_figsize == (8.0, 3.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sampling_rate_hz": 0},
        {"sampling_rate_hz": float("nan")},
        {"sampling_rate_hz": float("inf")},
        {"sampling_rate_hz": True},
        {"min_samples": 1},
        {"min_samples": 400.5},
        {"min_samples": 500, "max_samples": 400},
        {"max_samples": 1000.5},
        {"max_upload_bytes": 100},
        {"max_upload_bytes": 2048.5},
        {"decision_threshold": 0.0},
        {"decision_threshold": 1.0},
        {"decision_threshold": float("nan")},
        {"peak_distance": 0},
        {"peak_distance": True},
        {"peak_height": float("nan")},
        {"peak_height": float("inf")},
        {"peak_height": False},
        {"plot_window_samples": 5},
        {"plot_window_samples": 20.5},
        {"plot_figsize_width": 0},
        {"plot_figsize_width": float("inf")},
        {"plot_figsize_height": float("nan")},
        {"plot_grid_alpha": 1.5},
        {"plot_grid_alpha": float("nan")},
        {"plot_grid_alpha": True},
        {"plot_peak_marker_size": 0},
        {"plot_peak_marker_size": float("inf")},
        {"default_port": 70000},
        {"default_port": True},
        {"force_cpu": "true"},
        {"tf_cpp_min_log_level": "9"},
    ],
)
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        CardioSenseConfig(**kwargs)


@pytest.mark.parametrize(
    "env",
    [
        {"CARDIOSENSE_SAMPLING_RATE_HZ": "nan"},
        {"CARDIOSENSE_SAMPLING_RATE_HZ": "inf"},
        {"CARDIOSENSE_DECISION_THRESHOLD": "nan"},
        {"CARDIOSENSE_PEAK_HEIGHT": "-inf"},
    ],
)
def test_load_config_rejects_nonfinite_env_values(env):
    with pytest.raises(ValueError):
        load_config(env)


def test_load_config_env_overrides():
    cfg = load_config(
        {
            "CARDIOSENSE_SAMPLING_RATE_HZ": "250",
            "CARDIOSENSE_MIN_SAMPLES": "500",
            "CARDIOSENSE_MAX_SAMPLES": "50000",
            "CARDIOSENSE_DECISION_THRESHOLD": "0.65",
            "CARDIOSENSE_PEAK_DISTANCE": "150",
            "CARDIOSENSE_FORCE_CPU": "false",
            "PORT": "9000",
        }
    )
    assert cfg.sampling_rate_hz == 250.0
    assert cfg.min_samples == 500
    assert cfg.max_samples == 50000
    assert cfg.decision_threshold == 0.65
    assert cfg.peak_distance == 150
    assert cfg.force_cpu is False
    assert cfg.default_port == 9000


def test_load_config_rejects_bad_bool():
    with pytest.raises(ValueError, match="Invalid boolean"):
        load_config({"CARDIOSENSE_FORCE_CPU": "maybe"})
