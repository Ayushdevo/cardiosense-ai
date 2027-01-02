"""Self-supervised and multimodal ECG foundation model toolkit."""

from __future__ import annotations

from cardiosense.foundation.augmentations import (
    add_baseline_wander,
    add_gaussian_noise,
    polarity_flip,
    random_amplitude_scale,
    random_lead_dropout,
    random_time_mask,
)
from cardiosense.foundation.clip import clip_infonce_loss, cosine_similarity_matrix, l2_normalize
from cardiosense.foundation.ecg_age import compute_ecg_age_gap
from cardiosense.foundation.embedding_bank import EmbeddingBank, EmbeddingRecord
from cardiosense.foundation.fewshot import PrototypeClassifier
from cardiosense.foundation.mae import apply_mae_mask_1d, create_patch_mask, mae_reconstruction_loss

__all__ = [
    "EmbeddingBank",
    "EmbeddingRecord",
    "PrototypeClassifier",
    "add_baseline_wander",
    "add_gaussian_noise",
    "apply_mae_mask_1d",
    "clip_infonce_loss",
    "compute_ecg_age_gap",
    "cosine_similarity_matrix",
    "create_patch_mask",
    "l2_normalize",
    "mae_reconstruction_loss",
    "polarity_flip",
    "random_amplitude_scale",
    "random_lead_dropout",
    "random_time_mask",
]
