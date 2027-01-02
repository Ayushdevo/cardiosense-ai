"""Lightweight key-value cache demonstrating streaming autoregressive ECG token decoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class StreamingKVCache:
    """Bounded FIFO key-value cache for continuous wearable ECG inference."""

    max_tokens: int = 128
    _keys: List[np.ndarray] = field(default_factory=list)
    _values: List[np.ndarray] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self._keys)

    def append(self, key: np.ndarray, value: np.ndarray) -> None:
        self._keys.append(np.asarray(key, dtype=np.float64).reshape(-1))
        self._values.append(np.asarray(value, dtype=np.float64).reshape(-1))
        if len(self._keys) > self.max_tokens:
            self._keys.pop(0)
            self._values.pop(0)

    def as_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self._keys:
            return np.empty((0, 0), dtype=np.float64), np.empty((0, 0), dtype=np.float64)
        return np.vstack(self._keys), np.vstack(self._values)

    def reset(self) -> None:
        self._keys.clear()
        self._values.clear()
