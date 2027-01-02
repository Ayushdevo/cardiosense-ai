"""Batch analyze a folder of ECG CSV recordings and emit a JSON summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cardiosense.pipeline import batch_analyze_directory


def _demo_scorer(batch: np.ndarray) -> np.ndarray:
    peak_ratio = np.max(np.abs(batch), axis=(1, 2))
    return np.clip(1.0 / (1.0 + np.exp(-(peak_ratio - 3.0))), 0.05, 0.95).reshape(-1, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sampling-rate", type=float, default=360.0)
    args = parser.parse_args(argv)
    results = batch_analyze_directory(args.directory, predict_fn=_demo_scorer, sampling_rate_hz=args.sampling_rate)
    print(json.dumps({"count": len(results), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
