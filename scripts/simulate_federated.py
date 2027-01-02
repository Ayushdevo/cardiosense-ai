"""Simulate federated learning rounds with differential privacy noise and accounting."""

from __future__ import annotations

import argparse
import json

import numpy as np

from cardiosense.federated import PrivacyAccountant, add_dp_gaussian_noise, simulate_federated_round


def run_simulation(rounds: int = 5, clients: int = 4, noise_multiplier: float = 1.1) -> dict:
    rng = np.random.default_rng(7)
    weights = np.zeros(16, dtype=np.float64)
    accountant = PrivacyAccountant(delta=1e-5)
    history = []
    counts = [120, 95, 180, 140][:clients]
    while len(counts) < clients:
        counts.append(100)
    for r in range(1, rounds + 1):
        grads = [
            add_dp_gaussian_noise(rng.normal(0.2, 0.5, size=16), max_norm=1.0, noise_multiplier=noise_multiplier, seed=r * 10 + i)
            for i in range(clients)
        ]
        out = simulate_federated_round(weights, grads, counts, lr=0.1)
        weights = out["global_weights"]
        eps = accountant.step(noise_multiplier=noise_multiplier, sample_rate=0.25)
        history.append({"round": r, "delta_norm": out["delta_norm"], "epsilon_spent": eps})
    return {"rounds": rounds, "clients": clients, "final_epsilon": accountant.epsilon_spent, "history": history}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--noise", type=float, default=1.1)
    args = parser.parse_args(argv)
    print(json.dumps(run_simulation(args.rounds, args.clients, args.noise), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
