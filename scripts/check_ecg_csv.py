"""Check basic ECG CSV input requirements locally without running a model."""
import argparse
from pathlib import Path

from ecg_csv import MAX_SAMPLES, read_samples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--min-samples", type=int, default=400)
    args = parser.parse_args(argv)
    if args.min_samples < 2:
        parser.error("--min-samples must be at least 2")
    if args.min_samples > MAX_SAMPLES:
        parser.error(f"--min-samples cannot exceed {MAX_SAMPLES}")
    try:
        samples = read_samples(args.recording)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if len(samples) < args.min_samples:
        parser.error(f"Found {len(samples)} samples; need at least {args.min_samples}.")
    window = samples[:args.min_samples]
    if min(window) == max(window):
        parser.error("ECG samples in the model window must not all have the same value.")
    print(f"CSV passed basic checks with {len(samples)} numeric ECG samples. No model was run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

