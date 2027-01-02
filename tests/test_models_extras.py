import numpy as np

from cardiosense.models.convnext1d import ConvNeXt1DBlock
from cardiosense.models.kv_cache import StreamingKVCache
from cardiosense.models.specs_flops import (
    estimate_ssm_flops,
    estimate_transformer_flops,
    parameter_memory_mb,
)


def test_convnext_kvcache_and_flops():
    x = np.random.default_rng(0).normal(size=(24, 16))
    y = ConvNeXt1DBlock(dim=16, kernel_size=7).forward(x)
    assert y.shape == x.shape and np.isfinite(y).all()

    cache = StreamingKVCache(max_tokens=3)
    for i in range(5):
        cache.append(np.full(4, float(i)), np.full(4, float(i) * 2.0))
    assert len(cache) == 3
    k, v = cache.as_arrays()
    assert k.shape == (3, 4) and v[-1, 0] == 8.0

    tf_f = estimate_transformer_flops(seq_len=1024, d_model=64, n_layers=4)
    ssm_f = estimate_ssm_flops(seq_len=1024, d_model=64, d_state=16, n_layers=4)
    assert tf_f["total_flops"] > 0 and ssm_f["total_flops"] > 0
    assert parameter_memory_mb(1_000_000, bytes_per_param=1) < parameter_memory_mb(1_000_000, bytes_per_param=4)
