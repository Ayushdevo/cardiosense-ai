"""Federated learning, differential privacy, and PHI de-identification helpers."""

from __future__ import annotations

from cardiosense.federated.aggregation import fedavg_aggregate, fedprox_penalty, simulate_federated_round
from cardiosense.federated.deidentify import PHI_KEYS, hash_subject_id, scrub_phi_metadata
from cardiosense.federated.privacy import PrivacyAccountant, add_dp_gaussian_noise, clip_l2_norm
from cardiosense.federated.sampling import select_clients_weighted
from cardiosense.federated.secure_agg import secure_aggregate_masked

__all__ = [
    "PHI_KEYS",
    "PrivacyAccountant",
    "add_dp_gaussian_noise",
    "clip_l2_norm",
    "fedavg_aggregate",
    "fedprox_penalty",
    "hash_subject_id",
    "scrub_phi_metadata",
    "secure_aggregate_masked",
    "select_clients_weighted",
    "simulate_federated_round",
]
