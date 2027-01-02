"""Explainable AI (XAI) attributions and faithfulness checks for 1D ECG models."""

from __future__ import annotations

from cardiosense.xai.clinical_mapping import (
    region_attribution_breakdown,
    summarize_explanation,
    top_salient_intervals,
)
from cardiosense.xai.faithfulness import deletion_insertion_auc
from cardiosense.xai.gradients import (
    input_gradient_attribution,
    integrated_gradients_1d,
    smoothgrad_1d,
)
from cardiosense.xai.occlusion import normalize_attribution, occlusion_sensitivity_1d
from cardiosense.xai.plot_overlay import render_attribution_overlay

__all__ = [
    "deletion_insertion_auc",
    "input_gradient_attribution",
    "integrated_gradients_1d",
    "normalize_attribution",
    "occlusion_sensitivity_1d",
    "region_attribution_breakdown",
    "render_attribution_overlay",
    "smoothgrad_1d",
    "summarize_explanation",
    "top_salient_intervals",
]
