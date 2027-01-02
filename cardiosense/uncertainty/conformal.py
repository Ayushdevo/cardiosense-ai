"""Distribution-free Split Conformal Prediction for safe cardiac AI classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute finite-sample conformal quantile ceil((n+1)*(1-alpha))/n."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")
    arr = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
    n = arr.size
    if n == 0:
        raise ValueError("Calibration scores must be non-empty")
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    idx = min(n - 1, max(0, int(np.ceil(level * n)) - 1))
    return float(arr[idx])


@dataclass
class BinaryConformalClassifier:
    """Split conformal wrapper guaranteeing marginal coverage >= 1 - alpha.

    Maps a binary probability p(Abnormal) to a prediction set subset of
    {"Normal", "Abnormal"}. When uncertainty is high, returns both labels to
    signal clinical deferral rather than overconfident single-label output.
    """

    alpha: float = 0.10
    q_hat: float | None = None
    labels: tuple[str, str] = ("Normal", "Abnormal")

    def calibrate(self, cal_probs_abnormal: Sequence[float], cal_labels: Sequence[int]) -> float:
        p = np.clip(np.asarray(cal_probs_abnormal, dtype=np.float64).reshape(-1), 0.0, 1.0)
        y = np.asarray(cal_labels, dtype=np.int64).reshape(-1)
        if p.size != y.size or p.size == 0:
            raise ValueError("cal_probs_abnormal and cal_labels must share non-zero length")
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("cal_labels must be binary (0=Normal, 1=Abnormal)")
        true_class_prob = np.where(y == 1, p, 1.0 - p)
        nonconformity = 1.0 - true_class_prob
        self.q_hat = conformal_quantile(nonconformity, self.alpha)
        return self.q_hat

    def predict_set(self, prob_abnormal: float) -> Dict[str, object]:
        if self.q_hat is None:
            raise RuntimeError("Classifier must be calibrated before calling predict_set")
        p_abn = min(max(float(prob_abnormal), 0.0), 1.0)
        p_norm = 1.0 - p_abn
        threshold = 1.0 - self.q_hat
        pred_set: List[str] = []
        if p_norm >= threshold:
            pred_set.append(self.labels[0])
        if p_abn >= threshold:
            pred_set.append(self.labels[1])
        ambiguous = len(pred_set) != 1
        return {
            "prediction_set": pred_set,
            "set_size": len(pred_set),
            "target_coverage": round(1.0 - self.alpha, 4),
            "alpha": self.alpha,
            "q_hat": round(self.q_hat, 5),
            "probability_threshold": round(threshold, 5),
            "abstain_or_defer": ambiguous,
        }


def default_binary_conformal(alpha: float = 0.10) -> BinaryConformalClassifier:
    """Return a conservative illustrative wrapper prior to site-specific calibration.

    Note: Uses a symmetric margin proxy (q_hat = 0.55) until calibrated on a held-out
    clinical validation cohort. Never treat uncalibrated margins as clinical guarantees.
    """
    return BinaryConformalClassifier(alpha=alpha, q_hat=0.55)


def evaluate_conformal_coverage(
    classifier: BinaryConformalClassifier,
    probs_abnormal: Sequence[float],
    labels: Sequence[int],
) -> Dict[str, float]:
    """Measure empirical coverage, mean set size, and abstention rate on a test set."""
    p = np.asarray(probs_abnormal, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if p.size != y.size or p.size == 0:
        raise ValueError("probs_abnormal and labels must share non-zero length")
    covered = 0
    total_size = 0
    abstains = 0
    for prob, label in zip(p, y):
        out = classifier.predict_set(float(prob))
        pset = out["prediction_set"]
        true_name = classifier.labels[int(label)]
        if true_name in pset:  # type: ignore[operator]
            covered += 1
        size = int(out["set_size"])  # type: ignore[arg-type]
        total_size += size
        if size != 1:
            abstains += 1
    return {
        "empirical_coverage": round(covered / p.size, 4),
        "target_coverage": round(1.0 - classifier.alpha, 4),
        "mean_set_size": round(total_size / p.size, 4),
        "abstention_rate": round(abstains / p.size, 4),
    }
