"""Efficient modern attention: Grouped-Query Attention (GQA), Sliding Window, and MLA KV compression."""

from __future__ import annotations

import numpy as np

from cardiosense.models.patch_embed import apply_rope_1d


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


class GroupedQueryAttention1D:
    """GQA sharing fewer KV heads across groups of Q heads to slash KV-cache memory."""

    def __init__(
        self,
        d_model: int = 32,
        n_q_heads: int = 4,
        n_kv_heads: int = 2,
        *,
        window_size: int | None = None,
        seed: int = 73,
    ) -> None:
        if d_model % n_q_heads != 0 or n_q_heads % n_kv_heads != 0:
            raise ValueError("Require d_model % n_q_heads == 0 and n_q_heads % n_kv_heads == 0")
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        self.window_size = window_size
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.wq = rng.normal(0.0, scale, size=(d_model, n_q_heads * self.head_dim))
        self.wk = rng.normal(0.0, scale, size=(d_model, n_kv_heads * self.head_dim))
        self.wv = rng.normal(0.0, scale, size=(d_model, n_kv_heads * self.head_dim))
        self.wo = rng.normal(0.0, scale, size=(d_model, d_model))

    @property
    def kv_memory_reduction_ratio(self) -> float:
        return round(self.n_q_heads / float(self.n_kv_heads), 2)

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        seq_len, d = arr.shape
        if d != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d}")
        q = (arr @ self.wq).reshape(seq_len, self.n_q_heads, self.head_dim)
        k = (arr @ self.wk).reshape(seq_len, self.n_kv_heads, self.head_dim)
        v = (arr @ self.wv).reshape(seq_len, self.n_kv_heads, self.head_dim)
        group_size = self.n_q_heads // self.n_kv_heads
        scale = np.sqrt(float(self.head_dim))
        heads = []
        for qh in range(self.n_q_heads):
            kvh = qh // group_size
            qi = apply_rope_1d(q[:, qh, :]) if self.head_dim % 2 == 0 else q[:, qh, :]
            ki = apply_rope_1d(k[:, kvh, :]) if self.head_dim % 2 == 0 else k[:, kvh, :]
            scores = (qi @ ki.T) / scale
            if self.window_size is not None:
                idx = np.arange(seq_len)
                mask = np.abs(idx[:, None] - idx[None, :]) > int(self.window_size)
                scores = np.where(mask, -1e9, scores)
            heads.append(_softmax(scores) @ v[:, kvh, :])
        return np.concatenate(heads, axis=-1) @ self.wo


class MultiHeadLatentAttention1D:
    """MLA-style low-rank latent KV compression drastically shrinking inference cache."""

    def __init__(self, d_model: int = 32, d_latent: int = 8, seed: int = 79) -> None:
        if d_latent < 1 or d_latent >= d_model:
            raise ValueError("Require 1 <= d_latent < d_model")
        self.d_model = d_model
        self.d_latent = d_latent
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.wq = rng.normal(0.0, scale, size=(d_model, d_model))
        self.w_dkv = rng.normal(0.0, scale, size=(d_model, d_latent))
        self.w_uk = rng.normal(0.0, 1.0 / np.sqrt(d_latent), size=(d_latent, d_model))
        self.w_uv = rng.normal(0.0, 1.0 / np.sqrt(d_latent), size=(d_latent, d_model))
        self.wo = rng.normal(0.0, scale, size=(d_model, d_model))

    @property
    def kv_compression_ratio(self) -> float:
        return round((2.0 * self.d_model) / float(self.d_latent), 2)

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        latent_kv = arr @ self.w_dkv  # Only this compact latent is cached!
        q = arr @ self.wq
        k = latent_kv @ self.w_uk
        v = latent_kv @ self.w_uv
        scores = (q @ k.T) / np.sqrt(float(self.d_model))
        return (_softmax(scores) @ v) @ self.wo
