"""Research pathway schemas for next-gen structural & systemic AI-ECG screening concepts.

Educational metadata only — the checked-in CNN is a single-lead MIT-BIH binary model
and does NOT screen for structural, amyloidosis, PH, LVSD, or occlusion MI conditions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ScreeningPathwaySpec:
    id: str
    title: str
    modality_required: str
    status: str
    suggested_confirmatory_test: str
    description: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


FRONTIER_SCREENING_PATHWAYS: List[ScreeningPathwaySpec] = [
    ScreeningPathwaySpec(
        id="omi_triage_bridge",
        title="Subtle Occlusion MI Triage Research Bridge",
        modality_required="12-lead ECG + symptom onset + serial troponins",
        status="concept_schema_only",
        suggested_confirmatory_test="Urgent cardiology evaluation & serial 12-lead ECG",
        description="Structured research checklist for acute coronary occlusion decision-support loops.",
    ),
    ScreeningPathwaySpec(
        id="lvsd_screening",
        title="Low LVEF / Heart Failure Screening Concept",
        modality_required="12-lead ECG (validated cohort required)",
        status="concept_schema_only",
        suggested_confirmatory_test="Transthoracic echocardiogram",
        description="Low-resource screening bridge prioritizing echocardiography for elevated risk scores.",
    ),
    ScreeningPathwaySpec(
        id="cardiac_amyloidosis",
        title="Cardiac Amyloidosis Early-Flag Pathway",
        modality_required="12-lead ECG + clinical red-flag history",
        status="concept_schema_only",
        suggested_confirmatory_test="Free light chains / Tc-PYP scintigraphy / cardiac MRI",
        description="Research pathway metadata for previously under-recognized infiltrative cardiomyopathy.",
    ),
    ScreeningPathwaySpec(
        id="pulmonary_hypertension",
        title="Pulmonary Hypertension Screening Bridge",
        modality_required="12-lead ECG + dyspnea context",
        status="concept_schema_only",
        suggested_confirmatory_test="Doppler echocardiography & specialist assessment",
        description="Educational workup schema bridging AI-ECG alerts to imaging confirmation.",
    ),
]


def list_screening_pathways() -> List[Dict[str, object]]:
    return [p.to_dict() for p in FRONTIER_SCREENING_PATHWAYS]
