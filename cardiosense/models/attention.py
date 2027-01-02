"""Pure-NumPy Multi-Head Self-Attention and Pre-LN SwiGLU Transformer block."""

from __future__ import annotations

import numpy as np

from cardiosense.models.patch_embed import apply_rope_1d


def _layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class MultiHeadSelfAttention1D:
    """Scaled dot-product multi-head self-attention with optional RoPE and causal mask."""

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 4,
        *,
        use_rope: bool = True,
        causal: bool = False,
        seed: int = 11,
    ) -> None:
        if d_model % n_heads != 0 or (use_rope and (d_model // n_heads) % 2 != 0):
            raise ValueError("d_model must be divisible by n_heads (even head_dim for RoPE)")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.causal = causal
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.wq = rng.normal(0.0, scale, size=(d_model, d_model))
        self.wk = rng.normal(0.0, scale, size=(d_model, d_model))
        self.wv = rng.normal(0.0, scale, size=(d_model, d_model))
        self.wo = rng.normal(0.0, scale, size=(d_model, d_model))

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        seq_len, d = arr.shape
        if d != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d}")
        q = (arr @ self.wq).reshape(seq_len, self.n_heads, self.head_dim)
        k = (arr @ self.wk).reshape(seq_len, self.n_heads, self.head_dim)
        v = (arr @ self.wv).reshape(seq_len, self.n_heads, self.head_dim)
        if self.use_rope:
            for h in range(self.n_heads):
                q[:, h, :] = apply_rope_1d(q[:, h, :])
                k[:, h, :] = apply_rope_1d(k[:, h, :])
        heads = []
        scale = np.sqrt(float(self.head_dim))
        for h in range(self.n_heads):
            scores = (q[:, h, :] @ k[:, h, :].T) / scale
            if self.causal:
                mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
                scores = np.where(mask, -1e9, scores)
            weights = _softmax(scores, axis=-1)
            heads.append(weights @ v[:, h, :])
        concat = np.concatenate(heads, axis=-1)
        return concat @ self.wo


class TransformerEncoderBlock1D:
    """Pre-LN Transformer block with RoPE attention and SwiGLU feed-forward network."""

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 4,
        mlp_ratio: int = 2,
        seed: int = 19,
    ) -> None:
        self.attn = MultiHeadSelfAttention1D(d_model, n_heads, use_rope=True, seed=seed)
        hidden = d_model * mlp_ratio
        rng = np.random.default_rng(seed + 5)
        scale = 1.0 / np.sqrt(d_model)
        self.w_gate = rng.normal(0.0, scale, size=(d_model, hidden))
        self.w_up = rng.normal(0.0, scale, size=(d_model, hidden))
        self.w_down = rng.normal(0.0, 1.0 / np.sqrt(hidden), size=(hidden, d_model))

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x + self.attn.forward(_layer_norm(x))
        normed = _layer_norm(h)
        ffn = (_silu(normed @ self.w_gate) * (normed @ self.w_up)) @ self.w_down
        return h + ffn
