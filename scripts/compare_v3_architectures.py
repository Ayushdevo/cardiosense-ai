"""Benchmark v3 frontier sequence blocks (Mamba-2 SSD, xLSTM, GQA, MLA, Hybrid)."""

from __future__ import annotations

import json

import numpy as np

from cardiosense.edge import benchmark_callable
from cardiosense.models import (
    GroupedQueryAttention1D,
    HybridECGFrontierBlock,
    Mamba2SSDBlock,
    MultiHeadLatentAttention1D,
    mLSTMBlock1D,
    sLSTMCell1D,
)


def main() -> int:
    x = np.random.default_rng(0).normal(size=(32, 16))
    ssd = Mamba2SSDBlock(d_model=16, n_heads=4, d_state=8)
    slstm = sLSTMCell1D(d_model=16)
    mlstm = mLSTMBlock1D(d_model=16)
    gqa = GroupedQueryAttention1D(d_model=16, n_q_heads=4, n_kv_heads=2, window_size=8)
    mla = MultiHeadLatentAttention1D(d_model=16, d_latent=4)
    hyb = HybridECGFrontierBlock(d_model=16)
    report = [
        benchmark_callable(lambda: ssd.forward(x), n_runs=5, name="mamba2_ssd"),
        benchmark_callable(lambda: slstm.forward(x), n_runs=5, name="xlstm_slstm"),
        benchmark_callable(lambda: mlstm.forward(x), n_runs=5, name="xlstm_mlstm"),
        benchmark_callable(lambda: gqa.forward(x), n_runs=5, name="gqa_window8"),
        benchmark_callable(lambda: mla.forward(x), n_runs=5, name="mla_latent4"),
        benchmark_callable(lambda: hyb.forward(x), n_runs=5, name="hybrid_conv_ssd_gqa"),
    ]
    print(json.dumps({"seq_len": 32, "d_model": 16, "benchmarks": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
