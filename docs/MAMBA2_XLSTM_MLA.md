# Frontier Sequence Backbones: Mamba-2 SSD, xLSTM, GQA & MLA (v3.0)

Beyond vanilla Transformers and first-generation SSMs, CardioSense AI v3 includes clean pure-NumPy reference implementations of:

- **Mamba-2 Structured State-Space Duality (`mamba2_ssd.py`)**: Multi-head semiseparable causal matrix formulation $Y = (L \odot C B^T) X$ bridging linear attention and state-space recurrence.
- **xLSTM (`xlstm.py`)**: Stabilized exponential-gated `sLSTMCell1D` and matrix-memory `mLSTMBlock1D` cells (inspired by xLSTM / TiRex-2 streaming time-series models).
- **Grouped-Query Attention (`efficient_attn.py`)**: Shares KV heads across Q-head groups with optional local sliding-window masking.
- **Multi-Head Latent Attention (`efficient_attn.py`)**: Low-rank KV latent compression dramatically reducing inference cache footprint.
- **Hybrid Frontier Block (`hybrid_frontier.py`)**: Stacks `ConvNeXt1D → Mamba-2 SSD → Windowed GQA`.

Run: `python -m scripts.compare_v3_architectures`
