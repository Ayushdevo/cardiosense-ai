from cardiosense.uncertainty.adaptive_conformal import AdaptiveConformalTracker
from cardiosense.uncertainty.ensemble import summarize_ensemble


def test_adaptive_conformal_and_ensemble():
    tracker = AdaptiveConformalTracker(target_alpha=0.10, step_size=0.05)
    a1 = tracker.update(covered=False)
    assert a1 < 0.10
    tracker.update(covered=True)
    assert tracker.empirical_coverage == 0.5

    ens = summarize_ensemble([0.1, 0.9, 0.2, 0.85])
    assert ens["high_disagreement"] is True
    unanimous = summarize_ensemble([0.9, 0.92, 0.95])
    assert unanimous["high_disagreement"] is False
