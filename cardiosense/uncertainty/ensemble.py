"""Deep-ensemble disagreement and predictive variance decomposition helpers."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def summarize_ensemble(probabilities: Sequence[float]) -> Dict[str, object]:
    """Summarize predictions from multiple ensemble members."""
    probs = np.clip(np.asarray(probabilities, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if probs.size < 2:
        raise ValueError("Ensemble requires at least 2 member predictions")
    votes = (probs > 0.5).astype(int)
    vote_frac = float(np.mean(votes))
    disagreement = min(vote_frac, 1.0 - vote_frac) * 2.0  # 0 = unanimous, 1 = 50/50 split
    return {
        "n_members": int(probs.size),
        "mean_probability": round(float(np.mean(probs)), 5),
        "std_probability": round(float(np.std(probs)), 5),
        "min_probability": round(float(np.min(probs)), 5),
        "max_probability": round(float(np.max(probs)), 5),
        "disagreement_score": round(disagreement, 4),
        "high_disagreement": bool(disagreement >= 0.4 or float(np.std(probs)) >= 0.20),
    }
