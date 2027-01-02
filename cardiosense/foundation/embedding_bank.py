"""Lightweight in-memory and JSON/NPZ vector bank for ECG embedding retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from cardiosense.foundation.clip import l2_normalize


@dataclass
class EmbeddingRecord:
    record_id: str
    embedding: np.ndarray
    metadata: Dict[str, object] = field(default_factory=dict)


class EmbeddingBank:
    """Cosine-similarity vector store for case retrieval and similarity search."""

    def __init__(self) -> None:
        self._records: List[EmbeddingRecord] = []

    def __len__(self) -> int:
        return len(self._records)

    def add(self, record_id: str, embedding: np.ndarray, metadata: Dict[str, object] | None = None) -> None:
        vec = l2_normalize(np.asarray(embedding, dtype=np.float64).reshape(-1))
        if self._records and vec.shape != self._records[0].embedding.shape:
            raise ValueError(f"Expected embedding dim {self._records[0].embedding.shape}, got {vec.shape}")
        self._records.append(EmbeddingRecord(record_id, vec, dict(metadata or {})))

    def search(self, query: np.ndarray, *, top_k: int = 3) -> List[Dict[str, object]]:
        if not self._records:
            return []
        q = l2_normalize(np.asarray(query, dtype=np.float64).reshape(-1))
        scored = []
        for rec in self._records:
            sim = float(np.dot(q, rec.embedding))
            scored.append(
                {
                    "record_id": rec.record_id,
                    "cosine_similarity": round(sim, 5),
                    "metadata": rec.metadata,
                }
            )
        scored.sort(key=lambda item: float(item["cosine_similarity"]), reverse=True)
        return scored[: max(1, int(top_k))]
