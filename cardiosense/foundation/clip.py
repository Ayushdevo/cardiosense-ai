"""Contrastive ECG-Text alignment utilities (InfoNCE loss, inspired by ECG-CLIP)."""

from __future__ import annotations

import numpy as np


def l2_normalize(embeddings: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def cosine_similarity_matrix(ecg_emb: np.ndarray, text_emb: np.ndarray) -> np.ndarray:
    """Return pairwise cosine similarity matrix (N_ecg, N_text)."""
    e = l2_normalize(ecg_emb)
    t = l2_normalize(text_emb)
    return e @ t.T


def clip_infonce_loss(
    ecg_emb: np.ndarray,
    text_emb: np.ndarray,
    *,
    temperature: float = 0.07,
) -> float:
    """Compute symmetric CLIP InfoNCE contrastive loss between paired ECG and text batches."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    sim = cosine_similarity_matrix(ecg_emb, text_emb) / temperature
    if sim.shape[0] != sim.shape[1] or sim.shape[0] == 0:
        raise ValueError("ecg_emb and text_emb must have identical non-zero batch size")

    def _row_ce(logits: np.ndarray) -> float:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        return float(-np.mean(np.diag(log_probs)))

    return 0.5 * (_row_ce(sim) + _row_ce(sim.T))
