"""Create a synthetic CSV for smoke-testing the upload workflow."""
import argparse
import csv
import math
from pathlib import Path


def write_demo(path, samples):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["MLII"])
        for i in range(samples):
            phase = (i % 360) / 360
            pulse = math.exp(-((phase - 0.22) / 0.018) ** 2)
            baseline = 0.03 * math.sin(2 * math.pi * phase)
            writer.writerow([f"{pulse + baseline:.8f}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=1080)
    args = parser.parse_args()
    if args.samples < 400:
        parser.error("--samples must be at least 400")
    try:
        write_demo(args.output, args.samples)
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
