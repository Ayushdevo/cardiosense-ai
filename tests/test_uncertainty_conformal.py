import numpy as np
import pytest

from cardiosense.uncertainty.conformal import (
    BinaryConformalClassifier,
    conformal_quantile,
    default_binary_conformal,
    evaluate_conformal_coverage,
)


def test_conformal_prediction_achieves_target_coverage():
    rng = np.random.default_rng(12)
    labels = rng.integers(0, 2, size=400)
    probs = np.clip(np.where(labels == 1, 0.78, 0.22) + rng.normal(0, 0.18, 400), 0.01, 0.99)
    cal_p, test_p = probs[:200], probs[200:]
    cal_y, test_y = labels[:200], labels[200:]

    clf = BinaryConformalClassifier(alpha=0.10)
    clf.calibrate(cal_p, cal_y)
    stats = evaluate_conformal_coverage(clf, test_p, test_y)
    assert stats["empirical_coverage"] >= 0.85
    assert 0.5 <= stats["mean_set_size"] <= 2.0

    proxy = default_binary_conformal(0.10)
    assert proxy.predict_set(0.50)["abstain_or_defer"] is True
    assert proxy.predict_set(0.95)["prediction_set"] == ["Abnormal"]
    with pytest.raises(ValueError):
        conformal_quantile(np.array([0.1, 0.2]), alpha=1.2)
