import numpy as np
import pytest

from cardiosense.generative import (
    MORPHOLOGY_PROFILES,
    cosine_beta_schedule,
    ddim_reverse_step,
    flow_matching_loss,
    forward_diffuse,
    ot_flow_interpolate,
    sample_euler_ode,
    sample_midpoint_ode,
    synthesize_ecg,
    synthetic_privacy_check,
)


def test_flow_matching_exact_linear_transport():
    x0 = np.zeros(16)
    x1 = np.ones(16) * 2.0
    xt, tv = ot_flow_interpolate(x0, x1, 0.25)
    assert np.allclose(xt, 0.5)
    assert np.allclose(tv, 2.0)
    assert flow_matching_loss(tv, tv) == 0.0

    euler = sample_euler_ode(lambda x, t: x1 - x0, x0, n_steps=10)
    rk2 = sample_midpoint_ode(lambda x, t: x1 - x0, x0, n_steps=5)
    assert np.allclose(euler, x1)
    assert np.allclose(rk2, x1)


def test_diffusion_schedule_and_ddim_step():
    sched = cosine_beta_schedule(20)
    assert sched["alpha_bar"][0] > sched["alpha_bar"][-1]
    x0 = np.linspace(-1.0, 1.0, 32)
    xt, eps = forward_diffuse(x0, float(sched["alpha_bar"][10]), seed=3)
    prev = ddim_reverse_step(xt, eps, float(sched["alpha_bar"][10]), float(sched["alpha_bar"][9]))
    assert prev.shape == x0.shape and np.isfinite(prev).all()


def test_synth_ecg_profiles_and_fidelity():
    for name in MORPHOLOGY_PROFILES:
        sig = synthesize_ecg(name, duration_s=3.0, sampling_rate_hz=200.0, seed=1)
        assert sig.shape == (600,) and np.isfinite(sig).all()
    with pytest.raises(ValueError):
        synthesize_ecg("not_a_profile")

    rng = np.random.default_rng(0)
    real = rng.normal(0.0, 1.0, size=(30, 8))
    synth = rng.normal(0.0, 1.0, size=(20, 8))
    stats = synthetic_privacy_check(real, synth)
    assert stats["exact_copy_fraction"] == 0.0
    assert stats["mmd_squared"] >= 0.0
