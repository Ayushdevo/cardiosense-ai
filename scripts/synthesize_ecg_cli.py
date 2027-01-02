"""Generate synthetic parametric ECG waveforms to CSV for safe local testing."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from cardiosense.generative import MORPHOLOGY_PROFILES, synthesize_ecg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=sorted(MORPHOLOGY_PROFILES), default="normal_sinus")
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--sampling-rate", type=float, default=360.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    samples = synthesize_ecg(args.profile, duration_s=args.duration, sampling_rate_hz=args.sampling_rate, seed=args.seed)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["MLII"])
        for val in samples:
            writer.writerow([f"{val:.8f}"])
    print(f"Wrote {len(samples)} synthetic {args.profile} samples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
