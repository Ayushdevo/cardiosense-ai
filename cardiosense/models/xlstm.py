"""Extended LSTM (xLSTM) reference blocks: sLSTM (exponential gating) & mLSTM (matrix memory).

Inspired by Beck et al. (xLSTM) and TiRex-2 streaming time-series backbones.
Pure-NumPy untrained educational reference implementation.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class sLSTMCell1D:
    """Scalar-memory xLSTM cell with stabilized exponential input/forget gates."""

    def __init__(self, d_model: int = 16, seed: int = 61) -> None:
        self.d_model = d_model
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.w_x = rng.normal(0.0, scale, size=(d_model, 4 * d_model))
        self.w_h = rng.normal(0.0, scale, size=(d_model, 4 * d_model))
        self.b = np.zeros(4 * d_model, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.d_model:
            raise ValueError(f"Expected (seq_len, {self.d_model}), got {arr.shape}")
        d = self.d_model
        c = np.zeros(d, dtype=np.float64)
        n = np.ones(d, dtype=np.float64)
        h = np.zeros(d, dtype=np.float64)
        m = np.zeros(d, dtype=np.float64)
        out = np.zeros_like(arr)
        for t in range(arr.shape[0]):
            gates = arr[t] @ self.w_x + h @ self.w_h + self.b
            i_pre, f_pre, o_pre, z_pre = np.split(gates, 4)
            # Log-domain stabilizer m_t avoids overflow with exponential gating.
            m_new = np.maximum(f_pre + m, i_pre)
            i_gate = np.exp(np.clip(i_pre - m_new, -30.0, 0.0))
            f_gate = np.exp(np.clip(f_pre + m - m_new, -30.0, 0.0))
            m = m_new
            c = f_gate * c + i_gate * np.tanh(z_pre)
            n = f_gate * n + i_gate
            o_gate = _sigmoid(o_pre)
            h = o_gate * (c / np.maximum(np.abs(n), 1e-6))
            out[t] = h
        return out


class mLSTMBlock1D:
    """Matrix-memory xLSTM block updating C_t = f_t C_{t-1} + i_t (v_t k_t^T)."""

    def __init__(self, d_model: int = 16, seed: int = 67) -> None:
        self.d_model = d_model
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.wq = rng.normal(0.0, scale, size=(d_model, d_model))
        self.wk = rng.normal(0.0, scale, size=(d_model, d_model))
        self.wv = rng.normal(0.0, scale, size=(d_model, d_model))
        self.wi = rng.normal(0.0, scale, size=(d_model,))
        self.wf = rng.normal(0.0, scale, size=(d_model,))

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.d_model:
            raise ValueError(f"Expected (seq_len, {self.d_model}), got {arr.shape}")
        d = self.d_model
        cov = np.zeros((d, d), dtype=np.float64)
        norm = np.zeros(d, dtype=np.float64)
        m = 0.0
        scale = 1.0 / np.sqrt(float(d))
        out = np.zeros_like(arr)
        for t in range(arr.shape[0]):
            xt = arr[t]
            q = xt @ self.wq
            k = (xt @ self.wk) * scale
            v = xt @ self.wv
            i_pre = float(np.dot(xt, self.wi))
            f_pre = float(np.dot(xt, self.wf))
            m_new = max(f_pre + m, i_pre)
            i_t = float(np.exp(np.clip(i_pre - m_new, -30.0, 0.0)))
            f_t = float(np.exp(np.clip(f_pre + m - m_new, -30.0, 0.0)))
            m = m_new
            cov = f_t * cov + i_t * np.outer(v, k)
            norm = f_t * norm + i_t * k
            denom = max(abs(float(np.dot(norm, q))), 1.0)
            out[t] = (cov @ q) / denom
        return arr + out
