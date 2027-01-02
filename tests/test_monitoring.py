import numpy as np

from cardiosense.monitoring import (
    TelemetryBuffer,
    build_model_card_data,
    detect_distribution_drift,
    evaluate_operational_alerts,
    evaluate_subgroup_fairness,
    render_model_card_markdown,
)


def test_drift_telemetry_fairness_alerts_and_card():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.0, 1.0, size=300)
    same = rng.normal(0.0, 1.0, size=300)
    shifted = rng.normal(2.0, 1.5, size=300)
    assert detect_distribution_drift(ref, same)["severity"] == "stable"
    assert detect_distribution_drift(ref, shifted)["severity"] in {"warning", "alert"}

    buf = TelemetryBuffer(maxlen=50)
    for _ in range(10):
        buf.record(result="Abnormal", probability_abnormal=0.8, sqi_score=0.35, latency_ms=2500.0, deferred=True)
    snap = buf.snapshot()
    assert snap["count"] == 10 and snap["abnormal_rate"] == 1.0
    alerts = evaluate_operational_alerts(snap)
    assert {a["code"] for a in alerts} == {"LOW_SQI", "HIGH_DEFERRAL", "HIGH_LATENCY"}

    fair = evaluate_subgroup_fairness(
        np.array([0, 1, 0, 1, 0, 1, 0, 1]),
        np.array([0, 1, 0, 1, 0, 0, 1, 1]),
        np.array(["A", "A", "A", "A", "B", "B", "B", "B"]),
    )
    assert fair["equalized_odds_diff"] is not None

    md = render_model_card_markdown(build_model_card_data())
    assert "CardioSense AI" in md
