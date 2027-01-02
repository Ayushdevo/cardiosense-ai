"""Zero-click EHR trigger simulator emitting draft FHIR R4 ServiceRequest JSON."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Dict

from cardiosense.clinical.schema import SAFETY_DISCLAIMER


def build_draft_service_request(
    *,
    triage_tier: str,
    reason_summary: str,
    subject_ref: str = "Patient/deidentified",
) -> Dict[str, object]:
    """Generate a non-binding draft FHIR R4 ServiceRequest for human clinician sign-off."""
    priority_map = {
        "priority_review": "urgent",
        "clinician_review": "routine",
        "reacquire_signal": "routine",
        "routine": "routine",
    }
    return {
        "resourceType": "ServiceRequest",
        "id": str(uuid.uuid4()),
        "status": "draft",
        "intent": "proposal",
        "priority": priority_map.get(triage_tier, "routine"),
        "category": [
            {
                "coding": [
                    {
                        "system": "http://snomed.info/sct",
                        "code": "164847006",
                        "display": "Standard electrocardiogram",
                    }
                ]
            }
        ],
        "code": {"text": "Clinician review of experimental AI-ECG finding"},
        "subject": {"reference": subject_ref},
        "authoredOn": datetime.now(timezone.utc).isoformat(),
        "note": [{"text": f"{reason_summary} | Requires clinician sign-off. {SAFETY_DISCLAIMER}"}],
    }
