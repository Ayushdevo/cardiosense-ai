from cardiosense.clinical import (
    build_structured_report,
    compute_triage_decision,
)


def test_triage_and_narrative_report():
    reacq = compute_triage_decision(result="Normal", probability_abnormal=0.1, sqi_score=0.2)
    assert reacq.tier == "reacquire_signal"

    prio = compute_triage_decision(result="Abnormal", probability_abnormal=0.92, sqi_score=0.88)
    assert prio.tier == "priority_review"

    routine = compute_triage_decision(result="Normal", probability_abnormal=0.05, sqi_score=0.9, heart_rate_bpm=72)
    assert routine.tier == "routine"

    report = build_structured_report(
        result="Normal",
        probability_abnormal=0.05,
        confidence_pct=95.0,
        heart_rate_bpm=72,
        sqi_grade="excellent",
        sqi_score=0.9,
        triage=routine,
        hrv_summary={"sdnn_ms": 42.0, "rmssd_ms": 38.0},
        intervals={"qrs_duration_ms": 88.0, "qtc_bazett_ms": 410.0},
    )
    data = report.to_dict()
    assert "72 BPM" in data["narrative_summary"]
    assert "not a medical device" in data["disclaimer"].lower()
