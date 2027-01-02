import numpy as np
from PIL import Image

from cardiosense.xai.clinical_mapping import (
    region_attribution_breakdown,
    summarize_explanation,
    top_salient_intervals,
)
from cardiosense.xai.plot_overlay import render_attribution_overlay


def test_clinical_mapping_and_overlay_plot():
    fs = 360.0
    attr = np.zeros(400)
    attr[100:130] = 1.0
    top = top_salient_intervals(attr, fs, top_k=2, segment_ms=100.0)
    assert len(top) == 2 and top[0]["mean_importance"] >= top[1]["mean_importance"]
    breakdown = region_attribution_breakdown(attr, np.array([115]), fs)
    assert breakdown["qrs_region"] > 0.7
    text = summarize_explanation(top, breakdown)
    assert "QRS complex" in text

    img = render_attribution_overlay(np.sin(np.linspace(0, 12, 400)), attr)
    assert isinstance(img, Image.Image) and img.size[0] > 0
