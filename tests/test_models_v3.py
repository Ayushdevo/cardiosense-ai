import numpy as np

from cardiosense.models import (
    GroupedQueryAttention1D,
    HybridECGFrontierBlock,
    Mamba2SSDBlock,
    MultiHeadLatentAttention1D,
    mLSTMBlock1D,
    sLSTMCell1D,
    ssd_causal_mask,
)


def test_mamba2_ssd_xlstm_gqa_mla_and_hybrid():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(16, 16))
    mask = ssd_causal_mask(6, np.full(6, -0.2))
    assert np.allclose(np.triu(mask, k=1), 0.0)

    ssd = Mamba2SSDBlock(d_model=16, n_heads=4, d_state=8)
    assert ssd.forward(x).shape == x.shape

    slstm = sLSTMCell1D(d_model=16)
    mlstm = mLSTMBlock1D(d_model=16)
    assert slstm.forward(x).shape == x.shape
    assert mlstm.forward(x).shape == x.shape

    gqa = GroupedQueryAttention1D(d_model=16, n_q_heads=4, n_kv_heads=2, window_size=4)
    assert gqa.kv_memory_reduction_ratio == 2.0
    assert gqa.forward(x).shape == x.shape

    mla = MultiHeadLatentAttention1D(d_model=16, d_latent=4)
    assert mla.kv_compression_ratio == 8.0
    assert mla.forward(x).shape == x.shape

    hyb = HybridECGFrontierBlock(d_model=16)
    out = hyb.forward(x)
    assert out.shape == x.shape and np.isfinite(out).all()
