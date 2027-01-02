"""Demonstrate Conditional Flow Matching (Euler/RK2) and DDIM reverse diffusion."""

from __future__ import annotations

import json

import numpy as np

from cardiosense.generative import (
    cosine_beta_schedule,
    ddim_reverse_step,
    flow_matching_loss,
    forward_diffuse,
    ot_flow_interpolate,
    sample_euler_ode,
    sample_midpoint_ode,
    synthesize_ecg,
)


def main() -> int:
    target = synthesize_ecg("normal_sinus", duration_s=1.0, sampling_rate_hz=128.0, noise_std=0.0)
    noise = np.random.default_rng(0).normal(0.0, 0.5, size=target.shape)
    x_t, v_target = ot_flow_interpolate(noise, target, 0.5)
    loss_zero = flow_matching_loss(v_target, v_target)
    euler = sample_euler_ode(lambda x, t: target - noise, noise, n_steps=16)
    midpoint = sample_midpoint_ode(lambda x, t: target - noise, noise, n_steps=8)
    sched = cosine_beta_schedule(20)
    noised, eps = forward_diffuse(target, float(sched["alpha_bar"][10]), seed=1)
    denoised = ddim_reverse_step(noised, eps, float(sched["alpha_bar"][10]), float(sched["alpha_bar"][9]))
    print(
        json.dumps(
            {
                "x_t_shape": list(x_t.shape),
                "oracle_flow_loss": round(loss_zero, 6),
                "euler_mse": round(float(np.mean((euler - target) ** 2)), 8),
                "midpoint_mse": round(float(np.mean((midpoint - target) ** 2)), 8),
                "ddim_step_finite": bool(np.isfinite(denoised).all()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
