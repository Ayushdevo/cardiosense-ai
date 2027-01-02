"""Run the CardioSense v3 deliberative reasoning agent on an ECG CSV or synthetic demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cardiosense.agent import run_agentic_ecg_copilot
from cardiosense.generative import synthesize_ecg
from ecg_csv import read_samples


def _demo_scorer(batch: np.ndarray) -> np.ndarray:
    score = np.clip(0.35 + 0.12 * np.std(batch, axis=(1, 2)), 0.05, 0.95)
    return score.reshape(-1, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, nargs="?", default=None)
    parser.add_argument("--profile", default="normal_sinus")
    parser.add_argument("--sampling-rate", type=float, default=360.0)
    args = parser.parse_args(argv)
    if args.csv_path is not None:
        samples = np.asarray(read_samples(args.csv_path), dtype=np.float64)
    else:
        samples = synthesize_ecg(args.profile, duration_s=5.0, sampling_rate_hz=args.sampling_rate)
    out = run_agentic_ecg_copilot(
        samples,
        sampling_rate_hz=args.sampling_rate,
        predict_fn=_demo_scorer,
    )
    print(
        json.dumps(
            {
                "agent_mode": out["agent_mode"],
                "final_consensus": out["final_consensus"],
                "consensus_probability": out["consensus_probability"],
                "prm_reward": out["prm_reward"],
                "reasoning_log": out["reasoning_log"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
