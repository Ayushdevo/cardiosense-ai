"""Model registry cataloging production CNN and next-gen reference ECG architectures."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelSpec:
    """Metadata descriptor for an ECG architecture in the CardioSense registry."""

    id: str
    name: str
    family: str
    complexity: str
    status: str
    input_length: int
    n_leads: int
    description: str
    references: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "cnn_mitbih_v1": ModelSpec(
        id="cnn_mitbih_v1",
        name="CardioSense CNN (MIT-BIH Binary)",
        family="1D CNN",
        complexity="O(L)",
        status="active_checkpoint",
        input_length=400,
        n_leads=1,
        description="Checked-in Keras binary ECG classifier loaded by Flask app (ecg_cnn_model.h5).",
        references=["MIT-BIH Arrhythmia Database"],
    ),
    "se_resnet1d": ModelSpec(
        id="se_resnet1d",
        name="SE-ResNet1D",
        family="Residual CNN + Channel Attention",
        complexity="O(L)",
        status="reference_builder",
        input_length=400,
        n_leads=1,
        description="Modern Squeeze-and-Excitation residual backbone for morphology-aware screening.",
        references=["Ribeiro et al. 2020", "Hu et al. SE-Net"],
    ),
    "ecg_transformer": ModelSpec(
        id="ecg_transformer",
        name="Patch-Transformer 1D (RoPE + SwiGLU)",
        family="Transformer / Foundation",
        complexity="O(P^2)",
        status="reference_builder",
        input_length=400,
        n_leads=1,
        description="Patch-tokenized ECG Transformer with Rotary Positional Embeddings and SwiGLU FFN.",
        references=["ECG-CLIP", "PatchTST", "RoFormer"],
    ),
    "ecg_mamba_ssm": ModelSpec(
        id="ecg_mamba_ssm",
        name="Bidirectional Selective SSM (ECG-Mamba style)",
        family="State Space Model (SSM)",
        complexity="O(L)",
        status="reference_numpy",
        input_length=400,
        n_leads=1,
        description="Linear-complexity selective state-space scan capturing long-range rhythm context.",
        references=["Gu & Dao Mamba", "ECG-Mamba", "S2M2ECG"],
    ),
    "sparse_moe_1d": ModelSpec(
        id="sparse_moe_1d",
        name="Sparse Top-K Mixture-of-Experts",
        family="Sparse MoE",
        complexity="O(L * k)",
        status="reference_numpy",
        input_length=400,
        n_leads=1,
        description="Conditional token routing with load-balancing auxiliary loss for rhythm specialization.",
        references=["Switch Transformer", "DeepSeekMoE"],
    ),
    "conv_bigru": ModelSpec(
        id="conv_bigru",
        name="Hybrid Conv1D + BiGRU",
        family="Hybrid Recurrent-CNN",
        complexity="O(L)",
        status="reference_builder",
        input_length=400,
        n_leads=1,
        description="Streaming-friendly convolutional encoder with bidirectional recurrent context.",
        references=["Hannun et al."],
    ),
    "mamba2_ssd": ModelSpec(
        id="mamba2_ssd",
        name="Mamba-2 Structured State-Space Duality (SSD)",
        family="State Space Duality (SSD)",
        complexity="O(L * S)",
        status="reference_numpy",
        input_length=400,
        n_leads=1,
        description="Multi-head semiseparable causal matrix duality connecting SSMs with linear attention.",
        references=["Dao & Gu Mamba-2 (2024)"],
    ),
    "xlstm_mlstm": ModelSpec(
        id="xlstm_mlstm",
        name="xLSTM (sLSTM + mLSTM Matrix Memory)",
        family="Extended Recurrent",
        complexity="O(L)",
        status="reference_numpy",
        input_length=400,
        n_leads=1,
        description="Stabilized exponential-gated recurrent cells with matrix covariance memory for streaming ECG.",
        references=["Beck et al. xLSTM", "TiRex-2"],
    ),
    "mla_gqa_hybrid": ModelSpec(
        id="mla_gqa_hybrid",
        name="Hybrid ConvNeXt + Mamba-2 SSD + GQA",
        family="Hybrid Frontier",
        complexity="O(L * W)",
        status="reference_numpy",
        input_length=400,
        n_leads=1,
        description="Three-stage hybrid combining local depthwise morphology, global SSD, and windowed GQA.",
        references=["Jamba", "Nemotron-H", "DeepSeek MLA"],
    ),
}


def list_models() -> List[Dict[str, object]]:
    """Return registry metadata for all registered architectures."""
    return [spec.to_dict() for spec in MODEL_REGISTRY.values()]


def get_model_spec(model_id: str) -> ModelSpec:
    if model_id not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model id {model_id!r}. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[model_id]
