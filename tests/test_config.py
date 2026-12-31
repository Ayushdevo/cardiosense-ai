"""Tests for centralized CardioSenseConfig and environment overrides."""

import pytest

from config import CardioSenseConfig, DEFAULT_CONFIG, load_config

FLOAT_FIELDS = [
    "sampling_rate_hz",
    "decision_threshold",
    "peak_height",
    "plot_figsize_width",
    "plot_figsize_height",
    "plot_grid_alpha",
    "plot_peak_marker_size",
]
INTEGER_FIELDS = [
    "min_samples",
    "max_samples",
    "max_upload_bytes",
    "peak_distance",
    "plot_window_samples",
    "default_port",
]
FLOAT_VARIABLES = {
    "CARDIOSENSE_SAMPLING_RATE_HZ": "sampling_rate_hz",
    "CARDIOSENSE_DECISION_THRESHOLD": "decision_threshold",
    "CARDIOSENSE_PEAK_HEIGHT": "peak_height",
}
INTEGER_VARIABLES = [
    "CARDIOSENSE_MIN_SAMPLES",
    "CARDIOSENSE_MAX_SAMPLES",
    "CARDIOSENSE_MAX_UPLOAD_BYTES",
    "CARDIOSENSE_PEAK_DISTANCE",
    "CARDIOSENSE_PLOT_WINDOW_SAMPLES",
    "PORT",
]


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
        {"min_samples": 1},
        {"min_samples": 500, "max_samples": 400},
        {"max_upload_bytes": 100},
        {"decision_threshold": 0.0},
        {"decision_threshold": 1.0},
        {"peak_distance": 0},
        {"plot_window_samples": 5},
        {"plot_figsize_width": 0},
        {"plot_grid_alpha": 1.5},
        {"plot_peak_marker_size": 0},
        {"default_port": 70000},
        {"tf_cpp_min_log_level": "9"},
    ],
)
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        CardioSenseConfig(**kwargs)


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


def test_default_config_without_overrides_matches_the_class_defaults():
    assert DEFAULT_CONFIG == CardioSenseConfig() == load_config({})


@pytest.mark.parametrize("field", FLOAT_FIELDS)
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_float_fields_are_rejected(field, value):
    with pytest.raises(ValueError, match=f"^{field} must be finite$"):
        CardioSenseConfig(**{field: float(value)})


@pytest.mark.parametrize("variable, field", FLOAT_VARIABLES.items())
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_environment_values_are_rejected(variable, field, value):
    with pytest.raises(ValueError, match=f"^{field} must be finite$"):
        load_config({variable: value})


@pytest.mark.parametrize("field", INTEGER_FIELDS)
@pytest.mark.parametrize("value", [True, False])
def test_boolean_integer_fields_are_rejected(field, value):
    with pytest.raises(ValueError, match=f"^{field} must be an integer, not a boolean$"):
        CardioSenseConfig(**{field: value})


@pytest.mark.parametrize("variable", INTEGER_VARIABLES)
@pytest.mark.parametrize("value", [True, False])
def test_load_config_does_not_convert_booleans_to_integers(variable, value):
    with pytest.raises(ValueError, match=f"^{variable} must be an integer, not a boolean$"):
        load_config({variable: value})


@pytest.mark.parametrize("variable", INTEGER_VARIABLES)
@pytest.mark.parametrize("value", ["true", "", "2.5"])
def test_malformed_integer_error_names_the_variable(variable, value):
    with pytest.raises(ValueError, match=f"^{variable} must be an integer"):
        load_config({variable: value})


@pytest.mark.parametrize("variable", FLOAT_VARIABLES)
def test_malformed_float_error_names_the_variable(variable):
    with pytest.raises(ValueError, match=f"^{variable} must be a number"):
        load_config({variable: "fast"})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sampling_rate_hz": 0.001},
        {"min_samples": 2},
        {"min_samples": 400, "max_samples": 400},
        {"max_upload_bytes": 1024},
        {"decision_threshold": 0.001},
        {"decision_threshold": 0.999},
        {"peak_distance": 1},
        {"peak_height": 0.0},
        {"peak_height": -1.0},
        {"plot_window_samples": 10},
        {"plot_figsize_width": 0.1, "plot_figsize_height": 0.1},
        {"plot_grid_alpha": 0.0},
        {"plot_grid_alpha": 1.0},
        {"plot_peak_marker_size": 0.1},
        {"default_port": 1},
        {"default_port": 65535},
        {"force_cpu": True},
        {"force_cpu": False},
    ],
)
def test_boundary_values_are_accepted(kwargs):
    cfg = CardioSenseConfig(**kwargs)
    assert {name: getattr(cfg, name) for name in kwargs} == kwargs
