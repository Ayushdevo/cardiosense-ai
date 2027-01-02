# Edge AI, Quantization & Benchmarking

Wearable and point-of-care cardiac screening requires compact, low-latency models. `cardiosense.edge` covers:

- **INT8 Quantization (`quantization.py`)**: Symmetric `int8` and asymmetric affine `uint8` simulators with SQNR (dB), MAE, max error, and cosine similarity diagnostics.
- **Pruning & Distillation (`compression.py`)**: Magnitude pruning masks, sparsity reports, and soft-target KL + hard-label binary knowledge distillation loss.
- **Latency Harness (`benchmark.py`)**: Warmup + p50/p95/p99 latency and throughput reporting.
- **TFLite Export (`export.py`)**: Dynamic-range quantization conversion helper.
- **Deployment Manifests (`onnx_spec.py`)**: Structured target specs (`cpu_int8`, `tflite_dynamic`, `onnx_opset17`, `wasm_simd`).

Try: `python -m scripts.quantize_demo --sparsity 0.5`
