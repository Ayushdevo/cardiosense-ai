"""Centralized, validated runtime configuration for CardioSense AI."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping, Optional


@dataclass(frozen=True)
class CardioSenseConfig:
    """Validated settings shared across CSV parsing, preprocessing, plotting, and API serving."""

    sampling_rate_hz: float = 360.0
    max_samples: int = 360 * 60 * 10
    min_samples: int = 400
    max_upload_bytes: int = 10 * 1024 * 1024
    decision_threshold: float = 0.5
    peak_distance: int = 200
    peak_height: float = 0.5
    plot_window_samples: int = 500
    plot_figsize_width: float = 8.0
    plot_figsize_height: float = 3.0
    plot_color: str = "royalblue"
    plot_grid_alpha: float = 0.3
    plot_peak_marker_size: float = 5.0
    default_host: str = "0.0.0.0"
    default_port: int = 8000
    force_cpu: bool = True
    tf_cpp_min_log_level: str = "2"

    def __post_init__(self) -> None:
        for name in (
            "sampling_rate_hz",
            "decision_threshold",
            "peak_height",
            "plot_figsize_width",
            "plot_figsize_height",
            "plot_grid_alpha",
            "plot_peak_marker_size",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        # bool is a subclass of int, so True would otherwise pass as 1.
        for name in (
            "min_samples",
            "max_samples",
            "max_upload_bytes",
            "peak_distance",
            "plot_window_samples",
            "default_port",
        ):
            if isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be an integer, not a boolean")
        if self.sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be positive")
        if self.min_samples < 2:
            raise ValueError("min_samples must be at least 2")
        if self.max_samples < self.min_samples:
            raise ValueError("max_samples must be greater than or equal to min_samples")
        if self.max_upload_bytes < 1024:
            raise ValueError("max_upload_bytes must be at least 1024 bytes")
        if not 0.0 < self.decision_threshold < 1.0:
            raise ValueError("decision_threshold must be strictly between 0 and 1")
        if self.peak_distance < 1:
            raise ValueError("peak_distance must be at least 1")
        if self.plot_window_samples < 10:
            raise ValueError("plot_window_samples must be at least 10")
        if self.plot_figsize_width <= 0 or self.plot_figsize_height <= 0:
            raise ValueError("plot figure dimensions must be positive")
        if not 0.0 <= self.plot_grid_alpha <= 1.0:
            raise ValueError("plot_grid_alpha must be between 0 and 1")
        if self.plot_peak_marker_size <= 0:
            raise ValueError("plot_peak_marker_size must be positive")
        if not 1 <= self.default_port <= 65535:
            raise ValueError("default_port must be between 1 and 65535")
        if self.tf_cpp_min_log_level not in {"0", "1", "2", "3"}:
            raise ValueError("tf_cpp_min_log_level must be one of '0', '1', '2', '3'")

    @property
    def max_upload_mb(self) -> float:
        return self.max_upload_bytes / (1024 * 1024)

    @property
    def plot_figsize(self) -> tuple[float, float]:
        return (self.plot_figsize_width, self.plot_figsize_height)


def _parse_bool(raw: str) -> bool:
    lower = raw.strip().lower()
    if lower in {"1", "true", "yes", "on"}:
        return True
    if lower in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _parse_int(env: Mapping[str, str], name: str) -> int:
    raw = env[name]
    # int(True) is 1, which would hide a boolean from CardioSenseConfig's own check.
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be an integer, not a boolean")
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def _parse_float(env: Mapping[str, str], name: str) -> float:
    raw = env[name]
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def load_config(environ: Optional[Mapping[str, str]] = None) -> CardioSenseConfig:
    """Build a validated ``CardioSenseConfig`` with optional ``CARDIOSENSE_*`` env overrides."""
    env = os.environ if environ is None else environ
    kwargs: dict[str, object] = {}

    if "CARDIOSENSE_SAMPLING_RATE_HZ" in env:
        kwargs["sampling_rate_hz"] = _parse_float(env, "CARDIOSENSE_SAMPLING_RATE_HZ")
    if "CARDIOSENSE_MAX_SAMPLES" in env:
        kwargs["max_samples"] = _parse_int(env, "CARDIOSENSE_MAX_SAMPLES")
    if "CARDIOSENSE_MIN_SAMPLES" in env:
        kwargs["min_samples"] = _parse_int(env, "CARDIOSENSE_MIN_SAMPLES")
    if "CARDIOSENSE_MAX_UPLOAD_BYTES" in env:
        kwargs["max_upload_bytes"] = _parse_int(env, "CARDIOSENSE_MAX_UPLOAD_BYTES")
    if "CARDIOSENSE_DECISION_THRESHOLD" in env:
        kwargs["decision_threshold"] = _parse_float(env, "CARDIOSENSE_DECISION_THRESHOLD")
    if "CARDIOSENSE_PEAK_DISTANCE" in env:
        kwargs["peak_distance"] = _parse_int(env, "CARDIOSENSE_PEAK_DISTANCE")
    if "CARDIOSENSE_PEAK_HEIGHT" in env:
        kwargs["peak_height"] = _parse_float(env, "CARDIOSENSE_PEAK_HEIGHT")
    if "CARDIOSENSE_PLOT_WINDOW_SAMPLES" in env:
        kwargs["plot_window_samples"] = _parse_int(env, "CARDIOSENSE_PLOT_WINDOW_SAMPLES")
    if "CARDIOSENSE_HOST" in env:
        kwargs["default_host"] = env["CARDIOSENSE_HOST"].strip() or "0.0.0.0"
    if "PORT" in env:
        kwargs["default_port"] = _parse_int(env, "PORT")
    if "CARDIOSENSE_FORCE_CPU" in env:
        kwargs["force_cpu"] = _parse_bool(env["CARDIOSENSE_FORCE_CPU"])
    if "TF_CPP_MIN_LOG_LEVEL" in env:
        kwargs["tf_cpp_min_log_level"] = env["TF_CPP_MIN_LOG_LEVEL"].strip()

    return CardioSenseConfig(**kwargs)  # type: ignore[arg-type]


DEFAULT_CONFIG = load_config()
