"""Input recording data-contract validator for production ECG pipelines."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def validate_recording_contract(
    signal: np.ndarray,
    sampling_rate_hz: float,
    *,
    min_samples: int = 400,
    max_samples: int = 216000,
    min_rate_hz: float = 50.0,
    max_rate_hz: float = 2000.0,
) -> Dict[str, object]:
    """Validate basic schema and physical bounds for an incoming ECG vector."""
    violations: List[str] = []
    arr = np.asarray(signal)
    if arr.ndim != 1:
        violations.append(f"Expected 1D signal, got {arr.ndim}D")
    elif arr.size < min_samples:
        violations.append(f"Too few samples ({arr.size} < {min_samples})")
    elif arr.size > max_samples:
        violations.append(f"Too many samples ({arr.size} > {max_samples})")
    if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
        violations.append("Signal contains non-numeric or non-finite values")
    if not (min_rate_hz <= sampling_rate_hz <= max_rate_hz):
        violations.append(f"Sampling rate {sampling_rate_hz} Hz outside [{min_rate_hz}, {max_rate_hz}]")
    return {"valid": len(violations) == 0, "violations": violations}
