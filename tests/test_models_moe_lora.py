import numpy as np

from cardiosense.models.lora import LoRALinearAdapter
from cardiosense.models.moe import SparseMoE1D


def test_moe_and_lora_zero_init_identity():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(10, 12))
    moe = SparseMoE1D(d_model=12, n_experts=4, top_k=2)
    y, aux_loss = moe.forward(x)
    assert y.shape == x.shape
    assert aux_loss > 0.0

    w = rng.normal(size=(12, 8))
    adapter = LoRALinearAdapter(w, rank=2, alpha=4.0)
    # Zero-initialized B means step-0 output matches base linear layer exactly.
    assert np.allclose(adapter.forward(x), x @ w)
    assert adapter.compression_ratio < 0.6
    adapter.lora_b += 0.1
    assert not np.allclose(adapter.merge(), w)
