"""Hybrid Conv-SSM-Attention block combining local morphology, global SSM, and attention."""

from __future__ import annotations

import numpy as np

from cardiosense.models.convnext1d import ConvNeXt1DBlock
from cardiosense.models.efficient_attn import GroupedQueryAttention1D
from cardiosense.models.mamba2_ssd import Mamba2SSDBlock


class HybridECGFrontierBlock:
    """Three-stage hybrid backbone (ConvNeXt1D -> Mamba-2 SSD -> GQA) for ECG streams."""

    def __init__(self, d_model: int = 16, seed: int = 83) -> None:
        self.conv = ConvNeXt1DBlock(dim=d_model, kernel_size=5, seed=seed)
        self.ssd = Mamba2SSDBlock(d_model=d_model, n_heads=4, d_state=8, seed=seed + 1)
        self.gqa = GroupedQueryAttention1D(d_model=d_model, n_q_heads=4, n_kv_heads=2, window_size=8, seed=seed + 2)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = self.conv.forward(x)
        h = self.ssd.forward(h)
        return h + self.gqa.forward(h)
