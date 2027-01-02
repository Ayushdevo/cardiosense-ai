"""Process-Reward Model (PRM) heuristic verifier scoring clinical reasoning steps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class StepVerification:
    """Verification outcome for a single step in a deliberative ECG reasoning trace."""

    step_name: str
    passed: bool
    reward: float
    rationale: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def verify_reasoning_steps(
    *,
    sqi_score: float,
    r_peak_count: int,
    probability_abnormal: float,
    conformal_set_size: int,
    xai_faithfulness_drop: float | None = None,
    has_disclaimer: bool = True,
) -> Dict[str, object]:
    """Score each intermediate reasoning checkpoint and compute aggregate PRM reward."""
    checks: List[StepVerification] = []

    checks.append(
        StepVerification(
            step_name="signal_quality_gate",
            passed=sqi_score >= 0.45,
            reward=1.0 if sqi_score >= 0.70 else (0.6 if sqi_score >= 0.45 else 0.1),
            rationale=f"SQI={sqi_score:.2f} ({'adequate' if sqi_score >= 0.45 else 'insufficient for reliable inference'}).",
        )
    )
    checks.append(
        StepVerification(
            step_name="beat_detection_support",
            passed=r_peak_count >= 2,
            reward=1.0 if r_peak_count >= 4 else (0.7 if r_peak_count >= 2 else 0.15),
            rationale=f"Detected {r_peak_count} candidate R-peaks.",
        )
    )
    borderline = 0.35 <= probability_abnormal <= 0.65
    unc_ok = (not borderline) or (conformal_set_size > 1)
    checks.append(
        StepVerification(
            step_name="uncertainty_calibration_consistency",
            passed=unc_ok,
            reward=1.0 if unc_ok else 0.3,
            rationale=(
                "Conformal set widens appropriately on borderline score."
                if unc_ok
                else "Borderline score paired with singleton prediction set."
            ),
        )
    )
    if xai_faithfulness_drop is not None:
        faith_ok = xai_faithfulness_drop >= 0.0
        checks.append(
            StepVerification(
                step_name="xai_faithfulness_check",
                passed=faith_ok,
                reward=1.0 if faith_ok else 0.25,
                rationale=f"Deletion score drop={xai_faithfulness_drop:.4f}.",
            )
        )
    checks.append(
        StepVerification(
            step_name="safety_disclaimer_present",
            passed=has_disclaimer,
            reward=1.0 if has_disclaimer else 0.0,
            rationale="Explicit non-medical-device disclaimer enforced." if has_disclaimer else "Missing safety disclaimer.",
        )
    )

    mean_reward = sum(c.reward for c in checks) / max(len(checks), 1)
    all_passed = all(c.passed for c in checks)
    return {
        "aggregate_reward": round(mean_reward, 4),
        "all_checks_passed": all_passed,
        "steps": [c.to_dict() for c in checks],
    }
