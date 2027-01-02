"""Adaptive Conformal Inference (ACI) tracker for streaming/non-stationary ECGs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class AdaptiveConformalTracker:
    """Gibbs-Candes online update adjusting alpha_t to maintain target coverage under drift."""

    target_alpha: float = 0.10
    step_size: float = 0.02
    alpha_t: float = 0.10
    history_covered: List[bool] = field(default_factory=list)

    def update(self, covered: bool) -> float:
        err = 0.0 if covered else 1.0
        self.alpha_t = min(0.95, max(0.01, self.alpha_t + self.step_size * (self.target_alpha - err)))
        self.history_covered.append(bool(covered))
        return round(self.alpha_t, 5)

    @property
    def empirical_coverage(self) -> float | None:
        if not self.history_covered:
            return None
        return round(sum(self.history_covered) / len(self.history_covered), 4)
