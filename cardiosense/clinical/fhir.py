"""HL7 FHIR R4 Observation & DiagnosticReport bundle exporter with LOINC codes."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Dict, List

from cardiosense.clinical.schema import SAFETY_DISCLAIMER

LOINC_CODES = {
    "heart_rate": ("8867-4", "Heart rate", "/min"),
    "qrs_duration": ("8633-0", "QRS duration", "ms"),
    "qtc_bazett": ("8636-3", "Q-T interval corrected", "ms"),
    "ecg_interpretation": ("11524-6", "EKG study", ""),
}


def _observation(
    *,
    obs_id: str,
    code: str,
    display: str,
    timestamp: str,
    subject_ref: str,
    value_quantity: float | None = None,
    unit: str | None = None,
    value_string: str | None = None,
) -> Dict[str, object]:
    resource: Dict[str, object] = {
        "resourceType": "Observation",
        "id": obs_id,
        "status": "preliminary",
        "code": {
            "coding": [
                {
                    "system": "http://loinc.org",
                    "code": code,
                    "display": display,
                }
            ],
            "text": display,
        },
        "subject": {"reference": subject_ref},
        "effectiveDateTime": timestamp,
    }
    if value_quantity is not None:
        vq: Dict[str, object] = {"value": round(float(value_quantity), 3)}
        if unit:
            vq["unit"] = unit
            vq["system"] = "http://unitsofmeasure.org"
            vq["code"] = unit
        resource["valueQuantity"] = vq
    elif value_string is not None:
        resource["valueString"] = value_string
    return resource


def build_fhir_r4_bundle(
    analysis: Dict[str, object],
    *,
    subject_ref: str = "Patient/deidentified",
    timestamp: str | None = None,
) -> Dict[str, object]:
    """Serialize a CardioSense AI v2 analysis result into an HL7 FHIR R4 Bundle."""
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    entries: List[Dict[str, object]] = []
    obs_refs: List[Dict[str, str]] = []

    def _add(obs: Dict[str, object]) -> None:
        oid = str(obs["id"])
        entries.append({"fullUrl": f"urn:uuid:{oid}", "resource": obs})
        obs_refs.append({"reference": f"urn:uuid:{oid}"})

    hr = analysis.get("heart_rate")
    if isinstance(hr, (int, float)):
        c, d, u = LOINC_CODES["heart_rate"]
        _add(_observation(obs_id=str(uuid.uuid4()), code=c, display=d, timestamp=ts, subject_ref=subject_ref, value_quantity=hr, unit=u))

    hrv = analysis.get("hrv")
    if isinstance(hrv, dict):
        intervals = hrv.get("intervals")
        if isinstance(intervals, dict):
            qrs = intervals.get("qrs_duration_ms")
            if isinstance(qrs, (int, float)):
                c, d, u = LOINC_CODES["qrs_duration"]
                _add(_observation(obs_id=str(uuid.uuid4()), code=c, display=d, timestamp=ts, subject_ref=subject_ref, value_quantity=qrs, unit=u))
            qtc = intervals.get("qtc_bazett_ms")
            if isinstance(qtc, (int, float)):
                c, d, u = LOINC_CODES["qtc_bazett"]
                _add(_observation(obs_id=str(uuid.uuid4()), code=c, display=d, timestamp=ts, subject_ref=subject_ref, value_quantity=qtc, unit=u))

    result_label = str(analysis.get("result", "Unknown"))
    conf = analysis.get("confidence", "")
    _add(
        _observation(
            obs_id=str(uuid.uuid4()),
            code="cardiosense-ai-label",
            display="CardioSense AI Experimental Classification",
            timestamp=ts,
            subject_ref=subject_ref,
            value_string=f"{result_label} (score: {conf}%)",
        )
    )

    c, d, _ = LOINC_CODES["ecg_interpretation"]
    report_id = str(uuid.uuid4())
    report = {
        "resourceType": "DiagnosticReport",
        "id": report_id,
        "status": "preliminary",
        "category": [
            {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                        "code": "ECG",
                        "display": "Electrocardiography",
                    }
                ]
            }
        ],
        "code": {"coding": [{"system": "http://loinc.org", "code": c, "display": d}]},
        "subject": {"reference": subject_ref},
        "effectiveDateTime": ts,
        "result": obs_refs,
        "conclusion": f"{result_label}. {SAFETY_DISCLAIMER}",
    }
    entries.append({"fullUrl": f"urn:uuid:{report_id}", "resource": report})

    return {
        "resourceType": "Bundle",
        "id": str(uuid.uuid4()),
        "type": "collection",
        "timestamp": ts,
        "entry": entries,
    }
