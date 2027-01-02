"""Client participation sampling strategies for federated training rounds."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np


def select_clients_weighted(
    client_ids: Sequence[str],
    client_sizes: Sequence[int],
    n_select: int,
    *,
    seed: int = 0,
) -> List[str]:
    """Sample a subset of hospital clients proportional to local cohort size."""
    if len(client_ids) != len(client_sizes) or not client_ids:
        raise ValueError("client_ids and client_sizes must share non-zero length")
    k = max(1, min(int(n_select), len(client_ids)))
    weights = np.asarray(client_sizes, dtype=np.float64)
    probs = weights / np.sum(weights)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(client_ids), size=k, replace=False, p=probs)
    return [str(client_ids[int(i)]) for i in idx]
