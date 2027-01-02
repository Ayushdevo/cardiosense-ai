# Changelog

## [3.0.0] — 2027-01-02
### Added
- **`cardiosense.reasoning`**: Adaptive test-time compute budget allocator, multi-view deliberative consensus, Process-Reward Model (PRM) step verifier, and longitudinal ECG trajectory comparator.
- **`cardiosense.models` (v3 frontier)**: Reference `Mamba2SSDBlock` (Structured State-Space Duality), `sLSTMCell1D` & `mLSTMBlock1D` (xLSTM), `GroupedQueryAttention1D` (GQA + sliding window), `MultiHeadLatentAttention1D` (MLA), and `HybridECGFrontierBlock`.
- **`cardiosense.generative`**: Conditional Flow Matching (OT linear path, MSE loss, Euler & RK2 midpoint ODE samplers), cosine-schedule 1D DDPM/DDIM diffusion, 7-profile parametric ECG synthesizer, and RBF-MMD² / nearest-neighbor memorization checks.
- **`cardiosense.screening`**: Research pathway metadata schemas (Occlusion MI, LVSD, cardiac amyloidosis, pulmonary hypertension) and draft HL7 FHIR R4 `ServiceRequest` EHR trigger builder.
- **`cardiosense.agent` & API v3**: Tool-calling deliberative ECG copilot (`/api/v3/frontier`, `/api/v3/synthesize`, `/api/v3/compare`, `/api/v3/reason`).
- **CLIs & Docs**: `run_reasoning_agent.py`, `demo_flow_matching.py`, `compare_v3_architectures.py`, `synthesize_ecg_cli.py`, and four v3 architecture guides in `docs/`.

## [2.0.0] — 2027-01-02
### Added
- **`cardiosense.signal`**: Butterworth bandpass/highpass/lowpass, 50/60 Hz notch, median baseline, Savitzky-Golay smoothing, polyphase resampling, MAD/z-score normalization, Welch PSD profiles, Ricker CWT wavelets, rhythm screening flags, and configurable denoising presets.
- **`cardiosense.quality`**: Composite SQI gate, artifact detectors (flatline, saturation, EMG, drift, jumps, polarity), rolling SQI timeline, and synthetic noise injectors.
- **`cardiosense.hrv`**: Pan-Tompkins QRS detector, ectopic RR filter, time/frequency (Lomb-Scargle)/nonlinear (Poincare, Sample Entropy) HRV, PR/QRS/QT/QTc heuristics, morphology templates, and rolling trends.
- **`cardiosense.xai`**: 1D occlusion sensitivity, Integrated Gradients, Input×Gradient, SmoothGrad, deletion/insertion AUC faithfulness, counterfactual search, attribution consensus, clinical interval mapping, and heatmap overlays.
- **`cardiosense.uncertainty`**: Temperature scaling, ECE/MCE/Brier score, split & adaptive conformal prediction, MC Dropout entropy/MI, Mahalanobis OOD detector, deep ensemble variance, and defer-to-clinician policy.
- **`cardiosense.models`**: Reference Selective & Bidirectional SSM (`ECG-Mamba` style), 1D Patch Embedding + RoPE, Pre-LN SwiGLU Transformer, ConvNeXt-1D, Sparse Top-K MoE, LoRA adapter, streaming KV-cache, Keras SE-ResNet1D/Transformer/Conv-BiGRU builders, FLOPs estimators, and model registry.
- **`cardiosense.foundation`**: SSL augmentations, MAE-1D masking/loss, ECG-CLIP InfoNCE loss, few-shot prototype classifier, embedding bank, quantile tokenizer, LLM prompt templates, and ECG-Age gap helper.
- **`cardiosense.multilead`**: 12-lead derivations, multi-lead CSV parser, Einthoven/Goldberger checks, cross-lead attention pooling, QRS axis estimation, SVD eigen-leads, and stacked strip plotting.
- **`cardiosense.edge`**: Symmetric/affine INT8 quantization, SQNR error metrics, pruning, distillation loss, latency benchmarking, TFLite export helper, and edge manifests.
- **`cardiosense.federated`**: FedAvg, FedProx, L2 clipping, DP Gaussian noise, privacy accountant, pairwise secure aggregation demo, and PHI metadata scrubber.
- **`cardiosense.clinical`**: Structured report schema, safety-first triage tiers, grounded narratives, HL7 FHIR R4 Bundle exporter (LOINC), and SHA-256 audit records.
- **`cardiosense.monitoring`**: PSI/KS drift detector, thread-safe telemetry ring buffer, subgroup fairness parity, operational alerts, schema contract validator, and model card generator.
- **`cardiosense.pipeline`**: Auditable step-based analysis pipeline with reflection checks and batch directory runner.
- **`cardiosense.web` & `app.py`**: REST API v2 blueprint (`/api/v2/*`) and `/dashboard` interactive studio UI (preserving all legacy endpoints).
- **CLI Suite (`scripts/`)**: `analyze_ecg_cli.py`, `benchmark_models.py`, `simulate_federated.py`, `evaluate_conformal.py`, `generate_model_card.py`, `batch_analyze.py`, `check_multilead_csv.py`, `quantize_demo.py`, `drift_check.py`.
- **Packaging & Docs**: `pyproject.toml`, `Dockerfile`, `.dockerignore`, `Makefile`, `CITATION.cff`, `ARCHITECTURE.md`, `MODEL_CARD.md`, `SECURITY.md`, `PRIVACY.md`, and deep-dive technical guides under `docs/`.

### Fixed
- Wrapped CSV streams lacking `.readable()` in `ecg_csv.py` for Python 3.9/3.10 compatibility.
