"""Benchmark reference next-gen ECG architectures (Selective SSM, Transformer, MoE, LoRA)."""

from __future__ import annotations

import argparse
import json

import numpy as np

from cardiosense.edge import benchmark_callable
from cardiosense.models import (
    BidirectionalSSMBlock,
    LoRALinearAdapter,
    PatchEmbedding1D,
    SparseMoE1D,
    TransformerEncoderBlock1D,
)


def run_benchmarks(seq_len: int = 400, patch_size: int = 16, d_model: int = 16, n_runs: int = 5) -> dict:
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(seq_len, 1))
    embed = PatchEmbedding1D(patch_size=patch_size, in_channels=1, d_model=d_model)
    tokens = embed.forward(raw)
    ssm = BidirectionalSSMBlock(d_model=d_model, d_state=8)
    tx = TransformerEncoderBlock1D(d_model=d_model, n_heads=4, mlp_ratio=2)
    moe = SparseMoE1D(d_model=d_model, n_experts=4, top_k=2)
    lora = LoRALinearAdapter(rng.normal(size=(d_model, d_model)), rank=4)
    return {
        "config": {"seq_len": seq_len, "patch_size": patch_size, "n_tokens": tokens.shape[0], "d_model": d_model},
        "benchmarks": [
            benchmark_callable(lambda: embed.forward(raw), n_runs=n_runs, name="patch_embedding_1d"),
            benchmark_callable(lambda: ssm.forward(tokens), n_runs=n_runs, name="bidirectional_ssm"),
            benchmark_callable(lambda: tx.forward(tokens), n_runs=n_runs, name="rope_swiglu_transformer"),
            benchmark_callable(lambda: moe.forward(tokens), n_runs=n_runs, name="sparse_moe_top2"),
            benchmark_callable(lambda: lora.forward(tokens), n_runs=n_runs, name="lora_linear_rank4"),
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=400)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args(argv)
    print(json.dumps(run_benchmarks(seq_len=args.seq_len, n_runs=args.runs), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
