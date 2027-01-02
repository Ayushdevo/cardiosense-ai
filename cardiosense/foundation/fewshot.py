"""Zero-shot / few-shot prototype classifier over ECG foundation embeddings."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from cardiosense.foundation.clip import l2_normalize


class PrototypeClassifier:
    """Nearest-centroid cosine classifier supporting rapid few-shot adaptation."""

    def __init__(self, temperature: float = 0.1) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.prototypes: Dict[str, np.ndarray] = {}

    def fit(self, class_embeddings: Dict[str, np.ndarray]) -> "PrototypeClassifier":
        if not class_embeddings:
            raise ValueError("class_embeddings must be non-empty")
        self.prototypes = {}
        for label, embs in class_embeddings.items():
            arr = np.atleast_2d(np.asarray(embs, dtype=np.float64))
            centroid = np.mean(l2_normalize(arr), axis=0)
            self.prototypes[label] = l2_normalize(centroid)
        return self

    def predict_proba(self, query_emb: np.ndarray) -> Dict[str, float]:
        if not self.prototypes:
            raise RuntimeError("PrototypeClassifier must be fit before prediction")
        q = l2_normalize(np.asarray(query_emb, dtype=np.float64).reshape(-1))
        labels: List[str] = list(self.prototypes.keys())
        logits = np.array(
            [float(np.dot(q, self.prototypes[lbl])) / self.temperature for lbl in labels],
            dtype=np.float64,
        )
        shifted = logits - np.max(logits)
        probs = np.exp(shifted)
        probs /= np.sum(probs)
        return {lbl: round(float(p), 5) for lbl, p in zip(labels, probs)}

    def predict(self, query_emb: np.ndarray) -> str:
        probs = self.predict_proba(query_emb)
        return max(probs, key=lambda k: probs[k])
