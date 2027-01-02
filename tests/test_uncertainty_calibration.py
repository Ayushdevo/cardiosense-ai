import numpy as np

from cardiosense.uncertainty.calibration import (
    apply_temperature_scaling,
    brier_score,
    calibration_metrics,
    fit_temperature_scaling,
)


def test_temperature_scaling_improves_overconfident_logits():
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 2, size=200)
    # Create genuinely overconfident logits (20% flipped labels with magnitude 5.0).
    noisy_labels = labels.copy()
    flip = rng.random(200) < 0.20
    noisy_labels[flip] = 1 - noisy_labels[flip]
    logits = np.where(noisy_labels == 1, 5.0, -5.0)
    temp = fit_temperature_scaling(logits, labels)
    assert temp > 1.0
    raw_p = 1.0 / (1.0 + np.exp(-logits))
    cal_p = np.array([apply_temperature_scaling(z, temp, is_logit=True) for z in logits])
    assert brier_score(cal_p, labels) <= brier_score(raw_p, labels) + 1e-3
    metrics = calibration_metrics(cal_p, labels, n_bins=8)
    assert 0.0 <= metrics["ece"] <= 1.0
    assert len(metrics["bins"]) > 0
