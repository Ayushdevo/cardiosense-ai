"""Post-training INT8 quantization simulation and error diagnostics for edge ECG AI."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def quantize_int8_symmetric(tensor: np.ndarray) -> Tuple[np.ndarray, float]:
    """Quantize a float array symmetrically into int8 [-127, 127], returning (q, scale)."""
    x = np.asarray(tensor, dtype=np.float64)
    max_abs = float(np.max(np.abs(x))) if x.size else 0.0
    if max_abs == 0.0:
        return np.zeros_like(x, dtype=np.int8), 1.0
    scale = max_abs / 127.0
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize_int8_symmetric(q: np.ndarray, scale: float) -> np.ndarray:
    """Reconstruct float64 tensor from symmetric int8 quantized tensor."""
    return np.asarray(q, dtype=np.float64) * float(scale)


def quantize_int8_affine(tensor: np.ndarray) -> Tuple[np.ndarray, float, int]:
    """Asymmetric affine uint8 [0, 255] quantization returning (q, scale, zero_point)."""
    x = np.asarray(tensor, dtype=np.float64)
    xmin = float(np.min(x)) if x.size else 0.0
    xmax = float(np.max(x)) if x.size else 0.0
    if xmax <= xmin:
        return np.zeros_like(x, dtype=np.uint8), 1.0, 0
    scale = (xmax - xmin) / 255.0
    zero_point = int(np.clip(round(-xmin / scale), 0, 255))
    q = np.clip(np.round(x / scale) + zero_point, 0, 255).astype(np.uint8)
    return q, scale, zero_point


def quantization_error_metrics(original: np.ndarray, reconstructed: np.ndarray) -> Dict[str, float]:
    """Measure MAE, max abs error, SQNR (dB), and cosine similarity."""
    a = np.asarray(original, dtype=np.float64).reshape(-1)
    b = np.asarray(reconstructed, dtype=np.float64).reshape(-1)
    err = a - b
    sig_pow = float(np.mean(a ** 2))
    err_pow = float(np.mean(err ** 2))
    sqnr = 10.0 * np.log10(max(sig_pow, 1e-12) / max(err_pow, 1e-12))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a, b) / denom) if denom > 0 else 1.0
    return {
        "mae": round(float(np.mean(np.abs(err))), 6),
        "max_abs_error": round(float(np.max(np.abs(err))), 6),
        "sqnr_db": round(float(sqnr), 2),
        "cosine_similarity": round(cos, 6),
        "memory_reduction_ratio": 4.0,
    }
