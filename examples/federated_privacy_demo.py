"""Example demonstrating federated FedAvg + differential privacy + secure aggregation."""

from __future__ import annotations

import numpy as np

from cardiosense.federated import (
    PrivacyAccountant,
    add_dp_gaussian_noise,
    scrub_phi_metadata,
    secure_aggregate_masked,
    simulate_federated_round,
)


def main() -> None:
    rng = np.random.default_rng(0)
    w = np.zeros(8)
    acct = PrivacyAccountant(delta=1e-5)
    grads = [add_dp_gaussian_noise(rng.normal(0.1, 0.3, 8), max_norm=1.0, noise_multiplier=1.2, seed=i) for i in range(3)]
    out = simulate_federated_round(w, grads, [150, 200, 100], lr=0.1)
    eps = acct.step(noise_multiplier=1.2, sample_rate=0.2)
    print("FedAvg round delta_norm:", out["delta_norm"], "epsilon:", eps)
    print("Secure aggregate mean:", np.round(secure_aggregate_masked(grads, seed=1), 4))
    print("Scrubbed meta:", scrub_phi_metadata({"patient_name": "Jane", "mrn": "999", "patient_id": "id42", "lead": "II"}))


if __name__ == "__main__":
    main()
