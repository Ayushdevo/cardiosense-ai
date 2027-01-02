# Model Card — CardioSense AI (v3.0.0)

> **Safety notice:** Educational and research use only. CardioSense AI is not a medical device and cannot diagnose, treat, or exclude any heart condition. Always seek evaluation by a qualified healthcare professional for symptoms or concerns.

## Model Details
- **Active checkpoint:** `ecg_cnn_model.h5` (1D CNN binary classifier, 400-sample input window)
- **Intended use:** Educational demos, signal-processing research, and AI transparency showcase.
- **Training data:** MIT-BIH Arrhythmia Database (single-lead MLII segments, legacy CNN checkpoint).
- **Reference architectures:** Next-generation sequence blocks (Selective SSM / Mamba, Patch-Transformer with RoPE/SwiGLU, ConvNeXt-1D, Sparse MoE, LoRA, SE-ResNet1D) are provided as **untrained architectural references** for research and benchmarking.

## Out-of-Scope Uses
- Clinical diagnosis or treatment decisions
- Emergency triage or life-critical patient monitoring
- Pediatric or unverified wearable hardware without site-specific validation and recalibration

## Ethical, Uncertainty & Fairness Considerations
- Conformal prediction margins default to a conservative proxy threshold (`q_hat = 0.55`) until calibrated on a held-out clinical cohort.
- Subgroup performance across age, sex, ethnicity, and acquisition hardware must be externally evaluated via `cardiosense.monitoring.fairness`.
- Input signals are SHA-256 fingerprinted in audit records; raw waveforms are never persisted.
