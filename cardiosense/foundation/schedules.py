"""Simple cosine-annealing with linear warmup learning-rate schedule helper."""

from __future__ import annotations

import math


def cosine_warmup_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    max_lr: float = 1e-3,
    min_lr: float = 1e-5,
) -> float:
    """Compute learning rate for SSL/foundation pretraining schedules."""
    if total_steps < 1 or warmup_steps < 0:
        raise ValueError("Invalid step counts")
    if step < warmup_steps and warmup_steps > 0:
        return max_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
