# Continuous Generative Biosignals: Flow Matching & Diffusion (v3.0)

`cardiosense.generative` showcases continuous-time generative modeling for synthetic ECG research:

- **Conditional Flow Matching (`flow_matching.py`)**: Straight-line optimal-transport interpolation $x_t = (1-t)x_0 + t x_1$, velocity MSE loss, Euler ODE sampler, and 2nd-order RK2 midpoint solver.
- **DDPM / DDIM Diffusion (`diffusion.py`)**: Cosine $\beta$-schedule, closed-form forward noising $x_t$, and deterministic DDIM reverse step ($\eta = 0$).
- **Parametric ECG Synthesizer (`ecg_synth.py`)**: Generates safe synthetic waveforms across 7 morphology profiles (`normal_sinus`, `sinus_brady`, `sinus_tachy`, `irregular_rr_proxy`, `wide_qrs_proxy`, `prolonged_qt_proxy`, `st_elevation_proxy`).
- **Fidelity & Privacy Checks (`fidelity.py`)**: Biased RBF-kernel MMD² and nearest-neighbor distance check to detect memorization.

Try: `python -m scripts.demo_flow_matching`
