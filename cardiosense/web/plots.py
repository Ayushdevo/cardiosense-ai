"""Additional v2 diagnostic plots: HRV Poincare scatter, PSD band bars, reliability curve."""

from __future__ import annotations

from io import BytesIO
from typing import Dict, List

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image


def _fig_to_image(fig: Figure) -> Image.Image:
    try:
        fig.tight_layout()
        with BytesIO() as buf:
            FigureCanvasAgg(fig).print_png(buf)
            buf.seek(0)
            with Image.open(buf) as img:
                return img.copy()
    finally:
        fig.clear()


def render_poincare_plot(rr_ms: np.ndarray, *, figsize: tuple[float, float] = (4.5, 4.2)) -> Image.Image:
    """Render HRV Poincare plot (RR_n vs RR_{n+1})."""
    rr = np.asarray(rr_ms, dtype=np.float64).reshape(-1)
    fig = Figure(figsize=figsize)
    ax = fig.subplots()
    if rr.size >= 2:
        ax.scatter(rr[:-1], rr[1:], color="#2459c4", alpha=0.75, s=28, edgecolors="white", linewidth=0.4)
        lo = float(np.min(rr)) * 0.92
        hi = float(np.max(rr)) * 1.08
        ax.plot([lo, hi], [lo, hi], "--", color="#94a3b8", linewidth=1.0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    else:
        ax.text(0.5, 0.5, "Insufficient beats for Poincare plot", ha="center", va="center")
    ax.set_title("HRV Poincare Plot", fontsize=11)
    ax.set_xlabel("RR(n) [ms]")
    ax.set_ylabel("RR(n+1) [ms]")
    ax.grid(alpha=0.25)
    return _fig_to_image(fig)


def render_band_power_chart(
    profile: Dict[str, float],
    *,
    figsize: tuple[float, float] = (6.0, 3.2),
) -> Image.Image:
    """Render horizontal bar chart of relative ECG spectral band powers."""
    fig = Figure(figsize=figsize)
    ax = fig.subplots()
    labels = list(profile.keys())
    values = [float(profile[k]) * 100.0 for k in labels]
    ax.barh(labels, values, color="#1d4ed8", alpha=0.85)
    ax.set_xlabel("Relative Power (%)")
    ax.set_title("ECG Spectral Band Profile", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    return _fig_to_image(fig)


def render_reliability_diagram(
    bins: List[Dict[str, float]],
    *,
    figsize: tuple[float, float] = (4.8, 4.2),
) -> Image.Image:
    """Render model calibration reliability diagram from calibration_metrics bins."""
    fig = Figure(figsize=figsize)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect calibration")
    if bins:
        confs = [float(b["mean_confidence"]) for b in bins]
        accs = [float(b["empirical_rate"]) for b in bins]
        ax.plot(confs, accs, "o-", color="#dc2626", label="Observed")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Frequency")
    ax.set_title("Reliability Diagram", fontsize=11)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    return _fig_to_image(fig)
