"""Federated learning, differential privacy, and PHI de-identification helpers."""

from __future__ import annotations

from cardiosense.federated.aggregation import fedavg_aggregate, fedprox_penalty, simulate_federated_round
from cardiosense.federated.deidentify import PHI_KEYS, hash_subject_id, scrub_phi_metadata
from cardiosense.federated.privacy import PrivacyAccountant, add_dp_gaussian_noise, clip_l2_norm

__all__ = [
    "PHI_KEYS",
    "PrivacyAccountant",
    "add_dp_gaussian_noise",
    "clip_l2_norm",
    "fedavg_aggregate",
    "fedprox_penalty",
    "hash_subject_id",
    "scrub_phi_metadata",
    "simulate_federated_round",
]
