"""Structured clinical ECG analysis report schema and safety disclaimer constants."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List

SAFETY_DISCLAIMER = (
    "Educational and research use only. CardioSense AI is not a medical device "
    "and cannot diagnose, treat, or exclude any heart condition. Always seek "
    "evaluation by a qualified healthcare professional for symptoms or concerns."
)


@dataclass(frozen=True)
class TriageDecision:
    """Rule-based non-diagnostic triage tiering incorporating SQI and uncertainty."""

    tier: str
    label: str
    action: str
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StructuredECGReport:
    """Grounded structured report consolidating all CardioSense AI v2 modules."""

    result: str
    probability_abnormal: float
    confidence_pct: float
    heart_rate_bpm: int | None
    triage: TriageDecision
    narrative_summary: str
    follow_up_checklist: List[str]
    disclaimer: str = SAFETY_DISCLAIMER

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["triage"] = self.triage.to_dict()
        return data
