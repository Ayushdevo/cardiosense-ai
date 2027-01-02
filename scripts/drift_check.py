"""Check distribution drift (PSI & KS-test) between two numeric sample files."""

from __future__ import annotations

import argparse
import json

import numpy as np

from cardiosense.monitoring import detect_distribution_drift


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shift", type=float, default=0.8)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    ref = rng.normal(0.0, 1.0, size=500)
    cur = rng.normal(args.shift, 1.1, size=500)
    print(json.dumps(detect_distribution_drift(ref, cur), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
