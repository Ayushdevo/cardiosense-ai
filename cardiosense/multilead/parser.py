"""Multi-lead ECG CSV parser detecting standard lead headers (I..V6, MLII, V1..V5)."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from cardiosense.multilead.leads import STANDARD_12_LEADS

_INDEX_NAMES = {"TIME", "TIMESTAMP", "TIME_S", "TIME_MS", "SAMPLE", "INDEX", "SAMPLE_INDEX"}


def read_multilead_csv(source: str | Path | io.IOBase) -> Dict[str, np.ndarray]:
    """Parse a rectangular header-bearing CSV into {lead_name: float64_array}."""
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8-sig")
        handle: io.StringIO = io.StringIO(text)
    else:
        raw = source.read()
        text = raw.decode("utf-8-sig") if isinstance(raw, (bytes, bytearray)) else str(raw)
        handle = io.StringIO(text)

    reader = csv.reader(handle, strict=True)
    header = next(reader, None)
    if not header:
        raise ValueError("Multi-lead CSV is empty")
    canonical = {name.upper(): name for name in STANDARD_12_LEADS}
    selected_cols: List[tuple[int, str]] = []
    for idx, raw_name in enumerate(header):
        cleaned = raw_name.strip().replace("'", "")
        upper = cleaned.upper()
        if not cleaned or upper in _INDEX_NAMES:
            continue
        selected_cols.append((idx, canonical.get(upper, cleaned)))
    if not selected_cols:
        raise ValueError("No ECG lead columns found in CSV header")

    buffers: Dict[str, List[float]] = {name: [] for _, name in selected_cols}
    for row in reader:
        if len(row) != len(header):
            raise ValueError("Every CSV row must match header column count")
        for idx, name in selected_cols:
            val = float(row[idx])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite sample encountered in lead {name!r}")
            buffers[name].append(val)
    if not any(buffers.values()):
        raise ValueError("Multi-lead CSV contains no sample rows")
    return {name: np.asarray(vals, dtype=np.float64) for name, vals in buffers.items()}
