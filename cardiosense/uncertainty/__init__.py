"""Uncertainty quantification, calibration, conformal prediction, and OOD detection."""

from __future__ import annotations

from cardiosense.uncertainty.adaptive_conformal import AdaptiveConformalTracker
from cardiosense.uncertainty.calibration import (
    apply_temperature_scaling,
    brier_score,
    calibration_metrics,
    fit_temperature_scaling,
)
from cardiosense.uncertainty.ensemble import summarize_ensemble
from cardiosense.uncertainty.risk_control import select_recall_threshold
from cardiosense.uncertainty.conformal import (
    BinaryConformalClassifier,
    conformal_quantile,
    default_binary_conformal,
    evaluate_conformal_coverage,
)
from cardiosense.uncertainty.mc_dropout import binary_entropy, mc_dropout_summary, run_mc_dropout
from cardiosense.uncertainty.ood import FeatureOODDetector
from cardiosense.uncertainty.selective import risk_coverage_curve, should_defer

__all__ = [
    "AdaptiveConformalTracker",
    "BinaryConformalClassifier",
    "FeatureOODDetector",
    "apply_temperature_scaling",
    "binary_entropy",
    "brier_score",
    "calibration_metrics",
    "conformal_quantile",
    "default_binary_conformal",
    "evaluate_conformal_coverage",
    "fit_temperature_scaling",
    "mc_dropout_summary",
    "risk_coverage_curve",
    "run_mc_dropout",
    "select_recall_threshold",
    "should_defer",
    "summarize_ensemble",
]
