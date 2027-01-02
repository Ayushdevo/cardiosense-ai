"""Lightweight edge deployment manifest builder and compatibility checker."""

from __future__ import annotations

from typing import Dict, List


SUPPORTED_EDGE_TARGETS = ("cpu_fp32", "cpu_int8", "tflite_dynamic", "onnx_opset17", "wasm_simd")


def build_edge_manifest(
    *,
    model_id: str,
    input_shape: List[int],
    target: str = "cpu_int8",
    max_latency_ms: float = 100.0,
    max_memory_mb: float = 16.0,
) -> Dict[str, object]:
    if target not in SUPPORTED_EDGE_TARGETS:
        raise ValueError(f"Unsupported edge target {target!r}. Choose from {SUPPORTED_EDGE_TARGETS}")
    return {
        "model_id": model_id,
        "input_shape": input_shape,
        "target": target,
        "constraints": {
            "max_latency_ms": float(max_latency_ms),
            "max_memory_mb": float(max_memory_mb),
        },
        "requires_recalibration_on_device": target in {"cpu_int8", "tflite_dynamic"},
    }
