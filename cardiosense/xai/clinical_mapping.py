"""Map raw 1D ECG saliency weights onto physiologically meaningful intervals."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from cardiosense.xai.occlusion import normalize_attribution


def top_salient_intervals(
    attribution: np.ndarray,
    sampling_rate_hz: float,
    *,
    top_k: int = 3,
    segment_ms: float = 120.0,
) -> List[Dict[str, object]]:
    """Return the top-k highest-attribution contiguous time intervals."""
    norm = normalize_attribution(attribution, absolute=True)
    if norm.size == 0:
        return []
    win = max(1, int(round(sampling_rate_hz * segment_ms / 1000.0)))
    n_segs = max(1, int(np.ceil(norm.size / win)))
    total_mass = max(float(np.sum(norm)), 1e-12)
    segments: List[Dict[str, object]] = []
    for i in range(n_segs):
        lo = i * win
        hi = min(norm.size, lo + win)
        mass = float(np.sum(norm[lo:hi])) / total_mass
        segments.append(
            {
                "start_sample": lo,
                "end_sample": hi,
                "start_sec": round(lo / sampling_rate_hz, 3),
                "end_sec": round(hi / sampling_rate_hz, 3),
                "mean_importance": round(float(np.mean(norm[lo:hi])), 4),
                "mass_fraction": round(mass, 4),
            }
        )
    segments.sort(key=lambda item: float(item["mean_importance"]), reverse=True)
    return segments[: max(1, int(top_k))]


def region_attribution_breakdown(
    attribution: np.ndarray,
    r_peaks: np.ndarray,
    sampling_rate_hz: float,
) -> Dict[str, float]:
    """Partition attribution mass between QRS neighborhood, ST-T segment, and baseline/P."""
    norm = normalize_attribution(attribution, absolute=True)
    n = norm.size
    if n == 0:
        return {"qrs_region": 0.0, "st_t_region": 0.0, "baseline_or_p_region": 0.0}
    mask_qrs = np.zeros(n, dtype=bool)
    mask_stt = np.zeros(n, dtype=bool)
    qrs_half = max(1, int(round(0.060 * sampling_rate_hz)))
    stt_start = max(1, int(round(0.060 * sampling_rate_hz)))
    stt_end = max(stt_start + 1, int(round(0.360 * sampling_rate_hz)))

    for pk in np.asarray(r_peaks, dtype=np.int64).reshape(-1):
        if 0 <= pk < n:
            mask_qrs[max(0, pk - qrs_half) : min(n, pk + qrs_half)] = True
            lo = min(n, pk + stt_start)
            hi = min(n, pk + stt_end)
            mask_stt[lo:hi] = True
    mask_stt &= ~mask_qrs
    mask_other = ~(mask_qrs | mask_stt)
    total = max(float(np.sum(norm)), 1e-12)
    return {
        "qrs_region": round(float(np.sum(norm[mask_qrs])) / total, 4),
        "st_t_region": round(float(np.sum(norm[mask_stt])) / total, 4),
        "baseline_or_p_region": round(float(np.sum(norm[mask_other])) / total, 4),
    }


def summarize_explanation(
    top_intervals: List[Dict[str, object]],
    region_breakdown: Dict[str, float],
    method: str = "occlusion_1d",
) -> str:
    """Format a concise plain-language summary of model attribution evidence."""
    dominant = max(region_breakdown, key=lambda k: region_breakdown[k]) if region_breakdown else "unknown"
    labels = {
        "qrs_region": "QRS complex neighborhood",
        "st_t_region": "ST-T wave segment",
        "baseline_or_p_region": "P-wave / baseline interval",
    }
    if not top_intervals:
        return f"Attribution ({method}) returned no dominant waveform interval."
    best = top_intervals[0]
    return (
        f"Using {method}, the model weighted the {labels.get(dominant, dominant)} most heavily "
        f"({region_breakdown.get(dominant, 0.0) * 100:.1f}% of saliency mass). "
        f"Highest-impact window: {best['start_sec']}s–{best['end_sec']}s "
        f"(samples {best['start_sample']}–{best['end_sample']})."
    )
