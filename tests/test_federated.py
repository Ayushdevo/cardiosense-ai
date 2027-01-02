import numpy as np

from cardiosense.federated import (
    PrivacyAccountant,
    add_dp_gaussian_noise,
    clip_l2_norm,
    fedavg_aggregate,
    fedprox_penalty,
    scrub_phi_metadata,
    simulate_federated_round,
)


def test_fedavg_dp_and_deidentify():
    w1 = np.array([1.0, 2.0])
    w2 = np.array([3.0, 4.0])
    avg = fedavg_aggregate([w1, w2], [1, 3])
    assert np.allclose(avg, [2.5, 3.5])
    assert fedprox_penalty(w1, w2, mu=0.1) > 0.0

    rnd = simulate_federated_round(np.zeros(2), [np.ones(2), np.full(2, 2.0)], [1, 1], lr=0.5)
    assert rnd["n_clients"] == 2 and rnd["delta_norm"] > 0.0

    clipped = clip_l2_norm(np.array([3.0, 4.0]), max_norm=2.5)
    assert abs(float(np.linalg.norm(clipped)) - 2.5) < 1e-9
    noisy = add_dp_gaussian_noise(np.array([3.0, 4.0]), max_norm=1.0, noise_multiplier=0.5, seed=0)
    assert noisy.shape == (2,)
    acct = PrivacyAccountant(delta=1e-5)
    eps = acct.step(noise_multiplier=1.2, sample_rate=0.1)
    assert eps > 0.0 and acct.steps == 1

    clean = scrub_phi_metadata({"patient_name": "Alice", "mrn": "123", "patient_id": "p42", "lead": "II"})
    assert "patient_name" not in clean and "mrn" not in clean
    assert clean["pseudonym_id"].startswith("subj_")
    assert clean["lead"] == "II"
