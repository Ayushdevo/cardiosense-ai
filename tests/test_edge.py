import numpy as np

from cardiosense.edge import (
    benchmark_callable,
    dequantize_int8_symmetric,
    distillation_loss_binary,
    magnitude_prune,
    quantization_error_metrics,
    quantize_int8_affine,
    quantize_int8_symmetric,
    sparsity_report,
)


def test_quantization_pruning_distillation_and_bench():
    rng = np.random.default_rng(5)
    w = rng.normal(0.0, 0.5, size=(64, 16))
    q, scale = quantize_int8_symmetric(w)
    rec = dequantize_int8_symmetric(q, scale)
    metrics = quantization_error_metrics(w, rec)
    assert metrics["sqnr_db"] > 30.0
    assert metrics["cosine_similarity"] > 0.999

    qa, s_a, zp = quantize_int8_affine(w)
    assert qa.dtype == np.uint8 and s_a > 0 and 0 <= zp <= 255

    pruned, _ = magnitude_prune(w, sparsity=0.5)
    assert 0.45 <= sparsity_report(pruned)["sparsity"] <= 0.55

    loss = distillation_loss_binary(0.8, 0.7, 1, temperature=2.0, alpha=0.5)
    assert loss > 0.0

    bench = benchmark_callable(lambda: np.sum(w), n_warmup=1, n_runs=5, name="sum")
    assert bench["runs"] == 5 and bench["mean_ms"] >= 0.0
