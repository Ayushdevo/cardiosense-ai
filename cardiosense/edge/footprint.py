"""Memory footprint estimator comparing FP32, FP16, INT8, and pruned weights."""

from __future__ import annotations

from typing import Dict


def compression_footprint_table(n_params: int, *, sparsity: float = 0.5) -> Dict[str, float]:
    """Estimate storage sizes in KB across quantization and sparsity tiers."""
    if n_params < 0 or not (0.0 <= sparsity < 1.0):
        raise ValueError("Invalid parameter count or sparsity")
    active = n_params * (1.0 - sparsity)
    return {
        "fp32_kb": round((n_params * 4) / 1024.0, 2),
        "fp16_kb": round((n_params * 2) / 1024.0, 2),
        "int8_kb": round((n_params * 1) / 1024.0, 2),
        "int8_pruned_kb": round((active * 1) / 1024.0, 2),
    }
