"""Batch processing helper for running the CardioSense v2 pipeline across CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from cardiosense.pipeline.runner import PredictFn, run_analysis_pipeline
from ecg_csv import read_samples


def batch_analyze_directory(
    directory: str | Path,
    *,
    predict_fn: PredictFn,
    sampling_rate_hz: float = 360.0,
    window_length: int = 400,
    include_xai: bool = False,
) -> List[Dict[str, object]]:
    """Run analysis over all *.csv files in directory, capturing per-file errors safely."""
    folder = Path(directory)
    results: List[Dict[str, object]] = []
    for path in sorted(folder.glob("*.csv")):
        try:
            samples = np.asarray(read_samples(path), dtype=np.float64)
            out = run_analysis_pipeline(
                samples,
                sampling_rate_hz=sampling_rate_hz,
                predict_fn=predict_fn,
                window_length=window_length,
                include_xai=include_xai,
            )
            results.append(
                {
                    "file": path.name,
                    "status": "ok",
                    "result": out["result"],
                    "confidence": out["confidence"],
                    "heart_rate": out["heart_rate"],
                    "sqi_score": out["signal_quality"]["composite_score"],  # type: ignore[index]
                    "triage_tier": out["clinical_report"]["triage"]["tier"],  # type: ignore[index]
                }
            )
        except Exception as exc:
            results.append({"file": path.name, "status": "error", "error": str(exc)})
    return results
