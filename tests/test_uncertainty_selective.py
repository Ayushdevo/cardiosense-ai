import numpy as np

from cardiosense.uncertainty.selective import risk_coverage_curve, should_defer


def test_should_defer_rules():
    assert should_defer(0.95, sqi_score=0.9, conformal_set_size=1)["defer"] is False
    assert should_defer(0.50, sqi_score=0.9)["defer"] is True
    assert should_defer(0.95, sqi_score=0.3)["defer"] is True
    assert should_defer(0.95, is_ood=True)["defer"] is True
    assert should_defer(0.95, conformal_set_size=2)["defer"] is True


def test_risk_coverage_curve():
    probs = np.array([0.05, 0.1, 0.45, 0.55, 0.88, 0.96])
    labels = np.array([0, 0, 1, 0, 1, 1])
    curve = risk_coverage_curve(probs, labels, n_points=5)
    assert len(curve) >= 2
    assert curve[0]["coverage"] >= curve[-1]["coverage"]
    assert curve[-1]["selective_risk"] <= curve[0]["selective_risk"]
