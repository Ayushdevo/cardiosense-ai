"""Stacked multi-lead ECG strip chart renderer (PNG Image)."""

from __future__ import annotations

from io import BytesIO
from typing import Dict

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image


def render_multilead_strip(
    leads: Dict[str, np.ndarray],
    *,
    max_samples: int = 500,
    title: str = "Multi-Lead ECG Strip",
) -> Image.Image:
    """Render each lead vertically stacked into a detached RGBA PIL Image."""
    if not leads:
        raise ValueError("leads dict must be non-empty")
    names = list(leads.keys())
    n_leads = len(names)
    fig = Figure(figsize=(9.0, max(2.5, 1.2 * n_leads)))
    try:
        axes = fig.subplots(n_leads, 1, sharex=True)
        if n_leads == 1:
            axes = [axes]
        for ax, name in zip(axes, names):
            sig = np.asarray(leads[name], dtype=np.float64)[:max_samples]
            ax.plot(sig, color="#173e75", linewidth=1.0)
            ax.set_ylabel(name, rotation=0, labelpad=24, va="center", fontsize=9)
            ax.grid(alpha=0.25)
        axes[0].set_title(title, fontsize=12)
        axes[-1].set_xlabel("Sample")
        fig.tight_layout()
        with BytesIO() as buf:
            FigureCanvasAgg(fig).print_png(buf)
            buf.seek(0)
            with Image.open(buf) as img:
                return img.copy()
    finally:
        fig.clear()
