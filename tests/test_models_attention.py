import numpy as np

from cardiosense.models.attention import MultiHeadSelfAttention1D, TransformerEncoderBlock1D


def test_attention_and_causal_masking():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(8, 16))
    attn = MultiHeadSelfAttention1D(d_model=16, n_heads=4, use_rope=True, causal=True, seed=5)
    y1 = attn.forward(x)
    x2 = x.copy()
    x2[6:] += 50.0
    y2 = attn.forward(x2)
    # Causal attention: modifying future tokens cannot affect earlier outputs.
    assert np.allclose(y1[:6], y2[:6], atol=1e-9)

    block = TransformerEncoderBlock1D(d_model=16, n_heads=4, mlp_ratio=2, seed=9)
    out = block.forward(x)
    assert out.shape == x.shape and np.isfinite(out).all()
