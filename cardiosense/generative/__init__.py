"""Continuous-time generative biosignal synthesis: Flow Matching, Diffusion, and physics ECG."""

from __future__ import annotations

from cardiosense.generative.diffusion import cosine_beta_schedule, ddim_reverse_step, forward_diffuse
from cardiosense.generative.ecg_synth import MORPHOLOGY_PROFILES, synthesize_ecg
from cardiosense.generative.fidelity import rbf_mmd_squared, synthetic_privacy_check
from cardiosense.generative.flow_matching import (
    flow_matching_loss,
    ot_flow_interpolate,
    sample_euler_ode,
    sample_midpoint_ode,
)

__all__ = [
    "MORPHOLOGY_PROFILES",
    "cosine_beta_schedule",
    "ddim_reverse_step",
    "flow_matching_loss",
    "forward_diffuse",
    "ot_flow_interpolate",
    "rbf_mmd_squared",
    "sample_euler_ode",
    "sample_midpoint_ode",
    "synthesize_ecg",
    "synthetic_privacy_check",
]
