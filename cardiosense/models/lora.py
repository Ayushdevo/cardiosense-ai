"""Low-Rank Adaptation (LoRA) linear adapter for parameter-efficient ECG fine-tuning."""

from __future__ import annotations

import numpy as np


class LoRALinearAdapter:
    """Zero-initialized low-rank residual delta: W_eff = W + (alpha / r) * (A @ B)."""

    def __init__(
        self,
        weight: np.ndarray,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        seed: int = 99,
    ) -> None:
        w = np.asarray(weight, dtype=np.float64)
        if w.ndim != 2:
            raise ValueError("weight must be 2D (in_features, out_features)")
        if rank < 1 or rank > min(w.shape):
            raise ValueError("rank must satisfy 1 <= rank <= min(weight.shape)")
        self.base_weight = w.copy()
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        rng = np.random.default_rng(seed)
        self.lora_a = rng.normal(0.0, 1.0 / np.sqrt(rank), size=(w.shape[0], rank))
        # Zero-init B so adapted model equals base model at step 0.
        self.lora_b = np.zeros((rank, w.shape[1]), dtype=np.float64)

    @property
    def trainable_parameter_count(self) -> int:
        return int(self.lora_a.size + self.lora_b.size)

    @property
    def compression_ratio(self) -> float:
        return round(self.trainable_parameter_count / max(self.base_weight.size, 1), 4)

    def effective_weight(self) -> np.ndarray:
        return self.base_weight + self.scaling * (self.lora_a @ self.lora_b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ self.effective_weight()

    def merge(self) -> np.ndarray:
        """Fold LoRA delta into base weights for zero-overhead inference."""
        return self.effective_weight().copy()
