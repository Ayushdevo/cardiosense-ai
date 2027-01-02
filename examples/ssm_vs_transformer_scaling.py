"""Example comparing Transformer O(L^2) vs Selective SSM O(L) FLOP scaling."""

from __future__ import annotations

from cardiosense.models.specs_flops import estimate_ssm_flops, estimate_transformer_flops


def main() -> None:
    print(f"{'SeqLen':>8} | {'Transformer FLOPs':>18} | {'SSM (Mamba) FLOPs':>18} | {'Attn Share':>10}")
    print("-" * 64)
    for seq_len in (256, 512, 1024, 2048, 4096):
        tf_f = estimate_transformer_flops(seq_len=seq_len, d_model=64, n_layers=4)
        ssm_f = estimate_ssm_flops(seq_len=seq_len, d_model=64, d_state=16, n_layers=4)
        print(
            f"{seq_len:>8} | {tf_f['total_flops']:>18,} | {ssm_f['total_flops']:>18,} | "
            f"{tf_f['attention_flops_share_pct']:>9}%"
        )


if __name__ == "__main__":
    main()
