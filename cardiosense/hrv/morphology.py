"""Heuristic ECG wave delineation, interval estimation, and beat morphology templates."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from cardiosense.signal.validation import ensure_1d_signal, ensure_sampling_rate


def extract_beat_windows(
    signal: object,
    peaks: np.ndarray,
    sampling_rate_hz: float,
    *,
    pre_ms: float = 250.0,
    post_ms: float = 450.0,
) -> np.ndarray:
    """Slice aligned beat templates centered on R-peaks."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=4)
    pre = max(1, int(round(fs * pre_ms / 1000.0)))
    post = max(1, int(round(fs * post_ms / 1000.0)))
    beats: List[np.ndarray] = []
    for pk in np.asarray(peaks, dtype=np.int64).reshape(-1):
        if pk - pre >= 0 and pk + post < x.size:
            beats.append(x[pk - pre : pk + post])
    if not beats:
        return np.empty((0, pre + post), dtype=np.float64)
    return np.vstack(beats)


def beat_morphology_consistency(beats: np.ndarray) -> Dict[str, float | None]:
    """Measure cosine similarity of individual beats against the median template."""
    arr = np.asarray(beats, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return {"beat_count": int(arr.shape[0]) if arr.ndim == 2 else 0, "mean_corr": None, "min_corr": None}
    template = np.median(arr, axis=0)
    t_norm = float(np.linalg.norm(template))
    if t_norm == 0.0:
        return {"beat_count": int(arr.shape[0]), "mean_corr": None, "min_corr": None}
    corrs = []
    for row in arr:
        r_norm = float(np.linalg.norm(row))
        if r_norm > 0.0:
            corrs.append(float(np.dot(row, template) / (r_norm * t_norm)))
    if not corrs:
        return {"beat_count": int(arr.shape[0]), "mean_corr": None, "min_corr": None}
    return {
        "beat_count": int(arr.shape[0]),
        "mean_corr": round(float(np.mean(corrs)), 4),
        "min_corr": round(float(np.min(corrs)), 4),
    }


def estimate_intervals(
    signal: object,
    peaks: np.ndarray,
    sampling_rate_hz: float,
    *,
    mean_rr_ms: float | None = None,
) -> Dict[str, float | None]:
    """Estimate median QRS duration, QT/QTc (Bazett & Fridericia), and ST deviation."""
    fs = ensure_sampling_rate(sampling_rate_hz)
    x = ensure_1d_signal(signal, min_length=16)
    pks = np.asarray(peaks, dtype=np.int64).reshape(-1)
    if pks.size == 0:
        return {
            "qrs_duration_ms": None,
            "qt_interval_ms": None,
            "qtc_bazett_ms": None,
            "qtc_fridericia_ms": None,
            "st_deviation_rel": None,
        }

    qrs_ms_list: List[float] = []
    qt_ms_list: List[float] = []
    st_dev_list: List[float] = []

    q_win = max(2, int(round(0.060 * fs)))
    s_win = max(2, int(round(0.070 * fs)))
    t_start = max(s_win, int(round(0.120 * fs)))
    t_end = max(t_start + 4, int(round(0.420 * fs)))
    st_off = max(2, int(round(0.080 * fs)))

    for pk in pks:
        if pk - q_win < 0 or pk + t_end >= x.size:
            continue
        r_amp = float(x[pk])
        baseline = float(np.median(x[max(0, pk - int(0.160 * fs)) : pk - q_win])) if pk > int(0.160 * fs) else 0.0
        q_idx = pk - q_win + int(np.argmin(x[pk - q_win : pk]))
        s_idx = pk + int(np.argmin(x[pk : pk + s_win]))
        qrs_ms = (s_idx - q_idx) * (1000.0 / fs)
        if 30.0 <= qrs_ms <= 220.0:
            qrs_ms_list.append(qrs_ms)
        t_seg = x[pk + t_start : pk + t_end]
        t_peak_rel = int(np.argmax(np.abs(t_seg - baseline)))
        t_end_idx = min(x.size - 1, pk + t_start + t_peak_rel + int(round(0.060 * fs)))
        qt_ms = (t_end_idx - q_idx) * (1000.0 / fs)
        if 200.0 <= qt_ms <= 650.0:
            qt_ms_list.append(qt_ms)
        j_idx = min(x.size - 1, s_idx + st_off)
        amp_scale = max(abs(r_amp - baseline), 1e-6)
        st_dev_list.append((float(x[j_idx]) - baseline) / amp_scale)

    qrs_med = float(np.median(qrs_ms_list)) if qrs_ms_list else None
    qt_med = float(np.median(qt_ms_list)) if qt_ms_list else None
    qtc_bazett = None
    qtc_frid = None
    if qt_med is not None and mean_rr_ms is not None and mean_rr_ms > 0.0:
        rr_sec = mean_rr_ms / 1000.0
        qtc_bazett = qt_med / (rr_sec ** 0.5)
        qtc_frid = qt_med / (rr_sec ** (1.0 / 3.0))

    return {
        "qrs_duration_ms": round(qrs_med, 1) if qrs_med is not None else None,
        "qt_interval_ms": round(qt_med, 1) if qt_med is not None else None,
        "qtc_bazett_ms": round(qtc_bazett, 1) if qtc_bazett is not None else None,
        "qtc_fridericia_ms": round(qtc_frid, 1) if qtc_frid is not None else None,
        "st_deviation_rel": round(float(np.median(st_dev_list)), 4) if st_dev_list else None,
    }
