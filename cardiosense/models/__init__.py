"""Next-generation ECG sequence architectures and model registry."""

from __future__ import annotations

from cardiosense.models.attention import MultiHeadSelfAttention1D, TransformerEncoderBlock1D
from cardiosense.models.builders import (
    build_ecg_transformer,
    build_hybrid_conv_gru,
    build_se_resnet1d,
)
from cardiosense.models.efficient_attn import GroupedQueryAttention1D, MultiHeadLatentAttention1D
from cardiosense.models.hybrid_frontier import HybridECGFrontierBlock
from cardiosense.models.lora import LoRALinearAdapter
from cardiosense.models.mamba2_ssd import Mamba2SSDBlock, ssd_causal_mask
from cardiosense.models.moe import SparseMoE1D
from cardiosense.models.patch_embed import PatchEmbedding1D, apply_rope_1d
from cardiosense.models.registry import MODEL_REGISTRY, ModelSpec, get_model_spec, list_models
from cardiosense.models.ssm import BidirectionalSSMBlock, SelectiveSSMBlock
from cardiosense.models.xlstm import mLSTMBlock1D, sLSTMCell1D

__all__ = [
    "BidirectionalSSMBlock",
    "GroupedQueryAttention1D",
    "HybridECGFrontierBlock",
    "LoRALinearAdapter",
    "MODEL_REGISTRY",
    "Mamba2SSDBlock",
    "ModelSpec",
    "MultiHeadLatentAttention1D",
    "MultiHeadSelfAttention1D",
    "PatchEmbedding1D",
    "SelectiveSSMBlock",
    "SparseMoE1D",
    "TransformerEncoderBlock1D",
    "apply_rope_1d",
    "build_ecg_transformer",
    "build_hybrid_conv_gru",
    "build_se_resnet1d",
    "get_model_spec",
    "list_models",
    "mLSTMBlock1D",
    "sLSTMCell1D",
    "ssd_causal_mask",
]
