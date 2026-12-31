"""Render each ECG plot with its own figure and detached image buffer."""
from io import BytesIO
from numbers import Integral, Real
import math
import numpy as np

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from config import DEFAULT_CONFIG


def render_ecg_plot(signal, peaks, heart_rate, *, config=None):
    cfg = DEFAULT_CONFIG if config is None else config
    if np.ma.is_masked(signal):
        raise ValueError("Plot signal must not contain masked samples")
    if isinstance(signal, (list, tuple)) and any(
            isinstance(value, (bool, np.bool_))
            for value in np.asarray(signal, dtype=object).flat):
        raise ValueError("Plot signal must contain numeric samples, not boolean values")
    samples = np.asarray(signal)
    if (samples.ndim != 1 or samples.size == 0 or samples.dtype.kind not in "iuf"
            or not np.isfinite(samples).all()):
        raise ValueError("Plot signal must contain finite numeric samples")
    if np.ma.is_masked(peaks):
        raise ValueError("ECG peaks must not contain masked sample indices")
    if isinstance(peaks, (str, bytes, bytearray)):
        raise ValueError("ECG peaks must be valid sample indices")
    try:
        peaks = list(peaks)
    except TypeError:
        raise ValueError("ECG peaks must be valid sample indices") from None
    if any(isinstance(peak, (bool, np.bool_)) or not isinstance(peak, Integral)
           or not 0 <= peak < len(samples) for peak in peaks):
        raise ValueError("ECG peaks must be valid sample indices")
    if heart_rate is not None and (isinstance(heart_rate, (bool, np.bool_))
            or not isinstance(heart_rate, Real) or not math.isfinite(heart_rate) or heart_rate < 0):
        raise ValueError("Heart rate must be finite and nonnegative")
    signal = samples
    figure = Figure(figsize=cfg.plot_figsize)
    try:
        axis = figure.subplots()
        window = signal[:cfg.plot_window_samples]
        axis.plot(window, color=cfg.plot_color, label="ECG Signal")
        visible_peaks = [peak for peak in peaks if 0 <= peak < len(window)]
        if visible_peaks:
            axis.plot(
                visible_peaks,
                [signal[peak] for peak in visible_peaks],
                "ro",
                markersize=cfg.plot_peak_marker_size,
            )
        bpm_label = f"{heart_rate} BPM" if heart_rate is not None else "-- BPM"
        axis.set_title(f"ECG Signal ({bpm_label})", fontsize=13)
        axis.set_xlabel("Sample")
        axis.set_ylabel("Amplitude")
        axis.grid(alpha=cfg.plot_grid_alpha)
        figure.tight_layout()
        with BytesIO() as output:
            FigureCanvasAgg(figure).print_png(output)
            output.seek(0)
            with Image.open(output) as image:
                return image.copy()
    finally:
        figure.clear()
