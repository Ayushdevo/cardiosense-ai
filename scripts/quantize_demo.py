"""Demonstrate post-training INT8 quantization and magnitude pruning error metrics."""

from __future__ import annotations

import argparse
import json

import numpy as np

from cardiosense.edge import (
    dequantize_int8_symmetric,
    magnitude_prune,
    quantization_error_metrics,
    quantize_int8_symmetric,
    sparsity_report,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    weights = rng.normal(0.0, 0.25, size=(128, 64))
    q, scale = quantize_int8_symmetric(weights)
    rec = dequantize_int8_symmetric(q, scale)
    pruned, _ = magnitude_prune(weights, sparsity=args.sparsity)
    print(
        json.dumps(
            {
                "quantization": quantization_error_metrics(weights, rec),
                "pruning": sparsity_report(pruned),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
