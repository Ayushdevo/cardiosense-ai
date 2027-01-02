"""Analytical FLOPs, MACs, and parameter memory estimators for 1D sequence models."""

from __future__ import annotations

from typing import Dict


def estimate_transformer_flops(seq_len: int, d_model: int, n_layers: int, mlp_ratio: int = 4) -> Dict[str, int]:
    """Approximate forward-pass FLOPs for a Pre-LN Transformer encoder."""
    qkv_proj = 3 * 2 * seq_len * d_model * d_model
    attn_scores = 2 * seq_len * seq_len * d_model
    attn_out = 2 * seq_len * d_model * d_model
    ffn = 2 * 2 * seq_len * d_model * (d_model * mlp_ratio)
    per_layer = qkv_proj + attn_scores + attn_out + ffn
    return {
        "seq_len": seq_len,
        "d_model": d_model,
        "n_layers": n_layers,
        "total_flops": per_layer * n_layers,
        "attention_flops_share_pct": round(100.0 * attn_scores / max(per_layer, 1)),
    }


def estimate_ssm_flops(seq_len: int, d_model: int, d_state: int, n_layers: int) -> Dict[str, int]:
    """Approximate linear O(L) forward-pass FLOPs for a Selective SSM / Mamba stack."""
    per_step = 4 * d_model * d_state + 2 * d_model * d_model
    total = per_step * seq_len * n_layers
    return {
        "seq_len": seq_len,
        "d_model": d_model,
        "d_state": d_state,
        "n_layers": n_layers,
        "total_flops": total,
    }


def parameter_memory_mb(n_params: int, *, bytes_per_param: int = 4) -> float:
    """Compute tensor storage footprint in megabytes (4=fp32, 2=fp16/bf16, 1=int8)."""
    return round((n_params * bytes_per_param) / (1024 * 1024), 4)
