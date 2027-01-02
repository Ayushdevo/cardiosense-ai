"""Edge AI quantization, pruning, distillation, export, and latency benchmarking."""

from __future__ import annotations

from cardiosense.edge.benchmark import benchmark_callable
from cardiosense.edge.compression import distillation_loss_binary, magnitude_prune, sparsity_report
from cardiosense.edge.export import export_keras_to_tflite
from cardiosense.edge.quantization import (
    dequantize_int8_symmetric,
    quantization_error_metrics,
    quantize_int8_affine,
    quantize_int8_symmetric,
)

__all__ = [
    "benchmark_callable",
    "dequantize_int8_symmetric",
    "distillation_loss_binary",
    "export_keras_to_tflite",
    "magnitude_prune",
    "quantization_error_metrics",
    "quantize_int8_affine",
    "quantize_int8_symmetric",
    "sparsity_report",
]
