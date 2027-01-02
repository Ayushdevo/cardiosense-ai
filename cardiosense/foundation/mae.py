"""Masked ECG Autoencoding (MAE-1D) patch masking and reconstruction loss."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def create_patch_mask(
    n_patches: int,
    *,
    mask_ratio: float = 0.50,
    seed: int | None = None,
) -> np.ndarray:
    """Return boolean mask of length n_patches where True indicates a masked patch."""
    if n_patches < 2:
        raise ValueError("n_patches must be >= 2")
    if not (0.0 < mask_ratio < 1.0):
        raise ValueError("mask_ratio must be strictly between 0 and 1")
    rng = np.random.default_rng(seed)
    n_mask = max(1, min(n_patches - 1, int(round(n_patches * mask_ratio))))
    idx = rng.choice(n_patches, size=n_mask, replace=False)
    mask = np.zeros(n_patches, dtype=bool)
    mask[idx] = True
    return mask


def apply_mae_mask_1d(
    signal: np.ndarray,
    patch_size: int,
    *,
    mask_ratio: float = 0.50,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero out masked patches of a 1D waveform and return (masked_signal, patch_mask)."""
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    n_patches = x.size // patch_size
    if n_patches < 2:
        raise ValueError("Signal must contain at least 2 full patches")
    trimmed = x[: n_patches * patch_size].copy()
    mask = create_patch_mask(n_patches, mask_ratio=mask_ratio, seed=seed)
    patches = trimmed.reshape(n_patches, patch_size)
    patches[mask] = 0.0
    return patches.reshape(-1), mask


def mae_reconstruction_loss(
    target: np.ndarray,
    predicted: np.ndarray,
    patch_mask: np.ndarray,
    patch_size: int,
) -> float:
    """Compute MSE strictly over masked patches (standard MAE pretraining objective)."""
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    y_hat = np.asarray(predicted, dtype=np.float64).reshape(-1)
    n_patches = patch_mask.size
    length = n_patches * patch_size
    y_p = y[:length].reshape(n_patches, patch_size)
    yh_p = y_hat[:length].reshape(n_patches, patch_size)
    if not np.any(patch_mask):
        return 0.0
    diff = yh_p[patch_mask] - y_p[patch_mask]
    return float(np.mean(diff ** 2))
