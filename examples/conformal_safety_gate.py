"""Example running conformal prediction + uncertainty-gated clinical deferral."""

from __future__ import annotations

import numpy as np

from cardiosense.uncertainty import (
    AdaptiveConformalTracker,
    BinaryConformalClassifier,
    evaluate_conformal_coverage,
    should_defer,
)


def main() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=600)
    p = np.clip(np.where(y == 1, 0.80, 0.20) + rng.normal(0.0, 0.18, 600), 0.01, 0.99)
    clf = BinaryConformalClassifier(alpha=0.10)
    q = clf.calibrate(p[:300], y[:300])
    print("Calibrated q_hat:", round(q, 4))
    print("Test coverage:", evaluate_conformal_coverage(clf, p[300:], y[300:]))
    print("Deferral on borderline p=0.52:", should_defer(0.52, sqi_score=0.90, conformal_set_size=2))

    tracker = AdaptiveConformalTracker(target_alpha=0.10, step_size=0.02)
    for covered in [True, True, False, True, True, False, True]:
        tracker.update(covered)
    print("ACI alpha_t:", round(tracker.alpha_t, 4), "coverage:", tracker.empirical_coverage)


if __name__ == "__main__":
    main()
