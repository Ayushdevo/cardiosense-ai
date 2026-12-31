"""Create a synthetic CSV for smoke-testing the upload workflow."""
import argparse
import csv
import math
from numbers import Integral
from pathlib import Path

from config import DEFAULT_CONFIG

MIN_SAMPLES = DEFAULT_CONFIG.min_samples
MAX_SAMPLES = DEFAULT_CONFIG.max_samples


def write_demo(path, samples):
    path = Path(path)
    if (isinstance(samples, bool) or not isinstance(samples, Integral)
            or not MIN_SAMPLES <= samples <= MAX_SAMPLES):
        raise ValueError(f"Sample count must be an integer from {MIN_SAMPLES} to {MAX_SAMPLES}")
    created = False
    try:
        with path.open("x", encoding="utf-8", newline="") as handle:
            created = True
            writer = csv.writer(handle)
            writer.writerow(["MLII"])
            for i in range(samples):
                phase = (i % 360) / 360
                pulse = math.exp(-((phase - 0.22) / 0.018) ** 2)
                baseline = 0.03 * math.sin(2 * math.pi * phase)
                writer.writerow([f"{pulse + baseline:.8f}"])
    except OSError:
        if created:
            path.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=1080)
    args = parser.parse_args(argv)
    try:
        write_demo(args.output, args.samples)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
