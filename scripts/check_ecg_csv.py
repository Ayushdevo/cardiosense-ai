"""Check basic ECG CSV input requirements locally without running a model."""
import argparse
import json
import math
from pathlib import Path

from config import DEFAULT_CONFIG
from ecg_csv import MAX_SAMPLES, read_samples


def inspect_samples(samples, min_samples, sampling_rate_hz):
    count = len(samples)
    scale = max(abs(x) for x in samples)
    if scale == 0:
        mean = 0.0
        std = 0.0
    else:
        scaled = [x / scale for x in samples]
        scaled_mean = sum(scaled) / count
        variance = sum((v - scaled_mean) ** 2 for v in scaled) / count
        mean = scaled_mean * scale
        std = math.sqrt(variance) * scale
    window = samples[:min_samples]
    return {
        "samples": count,
        "min_samples": min_samples,
        "sampling_rate_hz": sampling_rate_hz,
        "duration_seconds": round(count / sampling_rate_hz, 3),
        "min": round(min(samples), 6),
        "max": round(max(samples), 6),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "window_has_variation": min(window) != max(window),
        "model_run": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--min-samples", type=int, default=DEFAULT_CONFIG.min_samples)
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=DEFAULT_CONFIG.sampling_rate_hz,
        help="Sampling rate in Hz used to estimate recording duration.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit validation and summary statistics as JSON.",
    )
    args = parser.parse_args(argv)
    if args.min_samples < 2:
        parser.error("--min-samples must be at least 2")
    if args.min_samples > MAX_SAMPLES:
        parser.error(f"--min-samples cannot exceed {MAX_SAMPLES}")
    if not math.isfinite(args.sampling_rate) or args.sampling_rate <= 0:
        parser.error("--sampling-rate must be a positive finite number")
    try:
        samples = read_samples(args.recording)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if len(samples) < args.min_samples:
        parser.error(f"Found {len(samples)} samples; need at least {args.min_samples}.")
    window = samples[:args.min_samples]
    if min(window) == max(window):
        parser.error("ECG samples in the model window must not all have the same value.")
    if args.json:
        report = inspect_samples(samples, args.min_samples, args.sampling_rate)
        report["status"] = "ok"
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    print(f"CSV passed basic checks with {len(samples)} numeric ECG samples. No model was run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
