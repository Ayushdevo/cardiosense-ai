"""Render ECG waveform overlaid with normalized XAI attribution heat shading."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from cardiosense.xai.occlusion import normalize_attribution


def render_attribution_overlay(
    signal_window: np.ndarray,
    attribution: np.ndarray,
    *,
    title: str = "ECG Explainability Overlay",
    figsize: tuple[float, float] = (8.0, 3.2),
) -> Image.Image:
    """Render a detached RGBA PNG image showing ECG signal shaded by saliency intensity."""
    x = np.asarray(signal_window, dtype=np.float64).reshape(-1)
    weights = normalize_attribution(attribution, absolute=True)
    if x.size != weights.size or x.size == 0:
        raise ValueError("signal_window and attribution must share a non-zero length")

    fig = Figure(figsize=figsize)
    try:
        ax = fig.subplots()
        idx = np.arange(x.size)
        ymin, ymax = float(np.min(x)), float(np.max(x))
        pad = max((ymax - ymin) * 0.15, 0.1)
        ax.imshow(
            weights.reshape(1, -1),
            aspect="auto",
            cmap="YlOrRd",
            alpha=0.55,
            extent=[0, x.size - 1, ymin - pad, ymax + pad],
            vmin=0.0,
            vmax=1.0,
        )
        ax.plot(idx, x, color="#0f2f6b", linewidth=1.3, label="Normalized ECG")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Sample")
        ax.set_ylabel("Normalized Amplitude")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        with BytesIO() as buf:
            FigureCanvasAgg(fig).print_png(buf)
            buf.seek(0)
            with Image.open(buf) as img:
                return img.copy()
    finally:
        fig.clear()
