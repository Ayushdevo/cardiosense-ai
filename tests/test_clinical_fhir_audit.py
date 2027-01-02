import numpy as np

from cardiosense.clinical import build_fhir_r4_bundle, create_audit_record, fingerprint_signal


def test_fhir_bundle_and_audit_record():
    payload = {
        "result": "Normal",
        "confidence": 91.5,
        "heart_rate": 72,
        "hrv": {"intervals": {"qrs_duration_ms": 92.0, "qtc_bazett_ms": 408.0}},
    }
    bundle = build_fhir_r4_bundle(payload, subject_ref="Patient/demo")
    assert bundle["resourceType"] == "Bundle"
    types = [e["resource"]["resourceType"] for e in bundle["entry"]]
    assert "DiagnosticReport" in types
    assert types.count("Observation") >= 3

    sig = np.linspace(0.0, 1.0, 100)
    audit = create_audit_record(
        signal=sig,
        model_id="cnn_mitbih_v1",
        config_snapshot={"fs": 360},
        result="Normal",
        triage_tier="routine",
        sqi_score=0.9,
        latency_ms=12.4,
    )
    assert audit["input_sha256"] == fingerprint_signal(sig)
    assert audit["sample_count"] == 100
