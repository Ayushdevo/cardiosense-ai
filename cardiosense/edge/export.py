"""Safe TFLite conversion helper with graceful fallback metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Dict


def export_keras_to_tflite(
    model: object,
    output_path: str | Path,
    *,
    dynamic_range_quantize: bool = True,
) -> Dict[str, object]:
    """Export a Keras model to TFLite flatbuffer format for mobile/edge deployment."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if dynamic_range_quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(tflite_bytes)
    return {
        "output_path": str(dst),
        "size_bytes": len(tflite_bytes),
        "quantized": dynamic_range_quantize,
    }
