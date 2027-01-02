"""Demonstrate distribution-free split conformal prediction coverage on synthetic logits."""

from __future__ import annotations

import argparse
import json

import numpy as np

from cardiosense.uncertainty import BinaryConformalClassifier, evaluate_conformal_coverage


def evaluate_demo(n_samples: int = 500, alpha: float = 0.10, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n_samples)
    probs = np.clip(np.where(labels == 1, 0.78, 0.22) + rng.normal(0.0, 0.20, n_samples), 0.01, 0.99)
    half = n_samples // 2
    clf = BinaryConformalClassifier(alpha=alpha)
    q_hat = clf.calibrate(probs[:half], labels[:half])
    report = evaluate_conformal_coverage(clf, probs[half:], labels[half:])
    return {"alpha": alpha, "q_hat": round(q_hat, 5), "evaluation": report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args(argv)
    print(json.dumps(evaluate_demo(args.samples, args.alpha), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
