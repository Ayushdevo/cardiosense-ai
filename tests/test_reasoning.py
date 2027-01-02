import numpy as np

from cardiosense.reasoning import (
    allocate_compute_budget,
    compare_longitudinal_ecgs,
    deliberate_on_ecg,
    verify_reasoning_steps,
)


def _ecg(fs=360.0, seconds=4.0):
    t = np.arange(int(fs * seconds)) / fs
    x = 0.02 * np.sin(2 * np.pi * t)
    for c in np.arange(0.3, seconds - 0.2, 0.8):
        x += np.exp(-((t - c) / 0.012) ** 2)
    return x


def test_compute_budget_and_prm():
    assert allocate_compute_budget(initial_prob=0.05, sqi_score=0.9)["mode"] == "fast_path"
    assert allocate_compute_budget(initial_prob=0.52, sqi_score=0.9)["mode"] == "deep_deliberation"
    assert allocate_compute_budget(initial_prob=0.05, sqi_score=0.3)["mode"] == "deep_deliberation"

    prm = verify_reasoning_steps(
        sqi_score=0.85,
        r_peak_count=5,
        probability_abnormal=0.5,
        conformal_set_size=2,
        xai_faithfulness_drop=0.12,
    )
    assert prm["all_checks_passed"] is True
    assert prm["aggregate_reward"] > 0.9


def test_deliberation_and_longitudinal_compare():
    sig = _ecg()
    out = deliberate_on_ecg(
        sig,
        sampling_rate_hz=360.0,
        predict_fn=lambda batch: np.full((batch.shape[0], 1), 0.51),
        sqi_score=0.85,
        r_peak_count=5,
        max_views=5,
    )
    assert out["compute_budget"]["mode"] == "deep_deliberation"
    assert len(out["hypotheses"]) >= 3
    assert out["prm_verification"]["all_checks_passed"] is True

    prior = {"heart_rate": 68, "uncertainty": {"probability_abnormal": 0.15}, "hrv": {"intervals": {"qrs_duration_ms": 88, "qtc_bazett_ms": 405}}}
    curr = {"heart_rate": 102, "uncertainty": {"probability_abnormal": 0.62}, "hrv": {"intervals": {"qrs_duration_ms": 115, "qtc_bazett_ms": 452}}}
    diff = compare_longitudinal_ecgs(prior, curr)
    assert diff["trend"] == "escalating_risk"
    assert len(diff["alerts"]) >= 3
