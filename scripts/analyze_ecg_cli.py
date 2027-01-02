"""Run the full CardioSense AI v2 analysis pipeline from the command line."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cardiosense.pipeline import run_analysis_pipeline
from ecg_csv import read_samples


def _heuristic_demo_scorer(batch: np.ndarray) -> np.ndarray:
    """Lightweight deterministic fallback scorer when --no-model is specified."""
    peak_ratio = np.max(np.abs(batch), axis=(1, 2))
    return np.clip(1.0 / (1.0 + np.exp(-(peak_ratio - 3.0))), 0.05, 0.95).reshape(-1, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Header-bearing ECG CSV file.")
    parser.add_argument("--sampling-rate", type=float, default=360.0)
    parser.add_argument("--preset", default="diagnostic")
    parser.add_argument("--include-xai", action="store_true")
    parser.add_argument("--include-fhir", action="store_true")
    parser.add_argument("--no-model", action="store_true", help="Skip TensorFlow model loading (uses heuristic demo scorer).")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    samples = np.asarray(read_samples(args.csv_path), dtype=np.float64)
    if args.no_model:
        predict_fn = _heuristic_demo_scorer
        model_id = "heuristic_demo_scorer"
    else:
        import app as app_mod

        predict_fn = lambda batch: app_mod.model.predict(batch, verbose=0)  # noqa: E731
        model_id = "cnn_mitbih_v1"

    result = run_analysis_pipeline(
        samples,
        sampling_rate_hz=args.sampling_rate,
        predict_fn=predict_fn,
        denoise_preset=args.preset,
        model_id=model_id,
        include_xai=args.include_xai,
        include_fhir=args.include_fhir,
    )
    rendered = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
