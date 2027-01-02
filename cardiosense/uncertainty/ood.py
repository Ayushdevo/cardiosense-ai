"""Out-of-distribution (OOD) detection via standardized / Mahalanobis feature distance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class FeatureOODDetector:
    """Detect atypical ECG feature vectors using regularized Mahalanobis distance."""

    mean: np.ndarray | None = None
    inv_cov: np.ndarray | None = None
    threshold: float | None = None

    def fit(self, features: np.ndarray, *, quantile: float = 0.99, reg: float = 1e-4) -> "FeatureOODDetector":
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 3:
            raise ValueError("features must be 2D with at least 3 samples")
        self.mean = np.mean(x, axis=0)
        cov = np.cov(x, rowvar=False)
        cov = np.atleast_2d(cov) + reg * np.eye(x.shape[1])
        self.inv_cov = np.linalg.pinv(cov)
        dists = np.array([self._mahalanobis(row) for row in x], dtype=np.float64)
        self.threshold = float(np.quantile(dists, quantile))
        return self

    def _mahalanobis(self, vec: np.ndarray) -> float:
        assert self.mean is not None and self.inv_cov is not None
        diff = vec - self.mean
        val = float(diff @ self.inv_cov @ diff)
        return float(np.sqrt(max(0.0, val)))

    def score(self, vec: np.ndarray) -> Dict[str, object]:
        if self.mean is None or self.inv_cov is None or self.threshold is None:
            raise RuntimeError("FeatureOODDetector must be fit before scoring")
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if v.shape != self.mean.shape:
            raise ValueError(f"Expected feature vector shape {self.mean.shape}, got {v.shape}")
        dist = self._mahalanobis(v)
        return {
            "mahalanobis_distance": round(dist, 4),
            "threshold": round(self.threshold, 4),
            "is_ood": bool(dist > self.threshold),
        }
