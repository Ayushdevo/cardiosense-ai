"""Next-generation ECG sequence architectures and model registry."""

from __future__ import annotations

from cardiosense.models.attention import MultiHeadSelfAttention1D, TransformerEncoderBlock1D
from cardiosense.models.builders import (
    build_ecg_transformer,
    build_hybrid_conv_gru,
    build_se_resnet1d,
)
from cardiosense.models.lora import LoRALinearAdapter
from cardiosense.models.moe import SparseMoE1D
from cardiosense.models.patch_embed import PatchEmbedding1D, apply_rope_1d
from cardiosense.models.registry import MODEL_REGISTRY, ModelSpec, get_model_spec, list_models
from cardiosense.models.ssm import BidirectionalSSMBlock, SelectiveSSMBlock

__all__ = [
    "BidirectionalSSMBlock",
    "LoRALinearAdapter",
    "MODEL_REGISTRY",
    "ModelSpec",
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
]
