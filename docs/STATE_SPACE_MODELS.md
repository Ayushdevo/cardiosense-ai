# State-Space Models (Mamba) & Next-Gen Architectures

Modern long-sequence ECG modeling addresses the quadratic $O(L^2)$ bottleneck of Transformers with linear-time $O(L)$ State-Space Models (SSMs) and sparse conditional computation.

`cardiosense.models` provides clean educational references:

- **`SelectiveSSMBlock` & `BidirectionalSSMBlock` (`ssm.py`)**: Input-dependent discretization ($\Delta_t, B_t, C_t$) and forward/reverse rhythm scanning inspired by `ECG-Mamba`.
- **`PatchEmbedding1D` & `apply_rope_1d` (`patch_embed.py`)**: Waveform patch tokenization with Rotary Positional Embeddings (norm-preserving orthogonal rotations).
- **`MultiHeadSelfAttention1D` & `TransformerEncoderBlock1D` (`attention.py`)**: Pre-LN Transformer with RoPE and SwiGLU FFN.
- **`ConvNeXt1DBlock` (`convnext1d.py`)**: Large-kernel depthwise separable 1D residual block.
- **`SparseMoE1D` (`moe.py`)**: Top-K token routing with auxiliary load-balancing loss.
- **`LoRALinearAdapter` (`lora.py`)**: Zero-initialized low-rank fine-tuning adapter with weight merging.
- **`StreamingKVCache` (`kv_cache.py`)**: Bounded FIFO cache for streaming token decoding.
- **`builders.py`**: Keras builders for `SE-ResNet1D`, `Patch-Transformer`, and `Conv1D + BiGRU`.
- **`specs_flops.py`**: Analytical FLOPs and parameter memory estimators.

Run `python -m scripts.benchmark_models --seq-len 400 --runs 5` to benchmark latency locally.
