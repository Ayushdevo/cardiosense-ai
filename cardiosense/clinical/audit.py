"""Privacy-preserving inference audit trail using SHA-256 digests (no raw ECG stored)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Dict

import numpy as np


def fingerprint_signal(signal: np.ndarray) -> str:
    """Return SHA-256 hex digest of a float64 signal buffer without retaining raw data."""
    arr = np.ascontiguousarray(signal, dtype=np.float64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def fingerprint_dict(payload: Dict[str, object]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def create_audit_record(
    *,
    signal: np.ndarray,
    model_id: str,
    config_snapshot: Dict[str, object],
    result: str,
    triage_tier: str,
    sqi_score: float,
    latency_ms: float,
) -> Dict[str, object]:
    """Build an immutable, PHI-free audit entry for model governance."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": fingerprint_signal(signal),
        "sample_count": int(np.asarray(signal).size),
        "model_id": model_id,
        "config_sha256": fingerprint_dict(config_snapshot),
        "result": result,
        "triage_tier": triage_tier,
        "sqi_score": round(float(sqi_score), 4),
        "latency_ms": round(float(latency_ms), 2),
    }
