# CardioSense AI v2 — Architecture Overview

> **Safety Notice:** Educational and research use only. Not a medical device and not cleared for clinical diagnosis.

## High-Level Pipeline

```mermaid
flowchart LR
    A["ECG CSV Upload"] --> B["Validation & Contract Check"]
    B --> C["Signal Quality Gate (SQI)"]
    C --> D["Multi-Stage Denoising Pipeline"]
    D --> E["Pan-Tompkins QRS & HRV / Morphology"]
    D --> F["Active CNN Model (ecg_cnn_model.h5)"]
    F --> G["Conformal Uncertainty & Deferral Policy"]
    F --> H["XAI Attribution (Occlusion / IG / SmoothGrad)"]
    E --> I["Grounded Clinical Report & Triage"]
    G --> I
    H --> I
    I --> J["Self-Check Reflection & Audit Hash"]
    J --> K["REST API v2 / Dashboard / HL7 FHIR R4"]
```

## Subpackages

| Package | Purpose |
| --- | --- |
| `cardiosense.signal` | Filtering (Butterworth, notch, median, Savitzky-Golay), resampling, normalization, spectral & wavelet features |
| `cardiosense.quality` | Composite SQI (SNR, kurtosis, drift, EMG, flatline, saturation, jumps, polarity), timeline & noise simulation |
| `cardiosense.hrv` | Pan-Tompkins QRS detector, time/frequency/nonlinear HRV, PR/QRS/QT/QTc heuristics, morphology templates |
| `cardiosense.xai` | 1D occlusion sensitivity, Integrated Gradients, SmoothGrad, deletion/insertion AUC, counterfactuals, overlays |
| `cardiosense.uncertainty` | Temperature scaling, ECE/MCE/Brier, split & adaptive conformal prediction, MC Dropout, OOD, ensembles |
| `cardiosense.models` | Reference Selective/Bidirectional SSM (ECG-Mamba style), RoPE + SwiGLU Transformer, ConvNeXt-1D, Sparse MoE, LoRA, SE-ResNet1D, FLOPs |
| `cardiosense.foundation` | SSL augmentations, MAE-1D masking, ECG-CLIP InfoNCE loss, few-shot prototypes, embedding bank, quantile tokenizer, ECG-Age |
| `cardiosense.multilead` | 12-lead derivations, Einthoven/Goldberger checks, cross-lead attention, electrical axis, SVD eigen-leads, strip plots |
| `cardiosense.edge` | Symmetric/affine INT8 quantization, pruning, distillation loss, latency benchmarking, TFLite export, edge manifests |
| `cardiosense.federated` | FedAvg/FedProx, DP clipping & Gaussian noise, privacy accountant, secure aggregation demo, PHI de-identification |
| `cardiosense.clinical` | Grounded narrative reports, safety-first triage tiers, HL7 FHIR R4 Bundle (LOINC), PHI-free SHA-256 audit logs |
| `cardiosense.monitoring` | PSI/KS drift, thread-safe telemetry ring buffer, subgroup fairness parity, operational alerts, model cards |
| `cardiosense.pipeline` | End-to-end auditable orchestrator, cross-stage reflection checks, directory batch runner |
| `cardiosense.web` | Flask REST API v2 blueprint, `/dashboard` interactive studio, Poincare/spectral/reliability plots |

## Backwards Compatibility

All legacy endpoints (`/`, `/analyze`, `/api/analyze`, `/api/health`) and root modules (`app.py`, `config.py`, `ecg_csv.py`, `ecg_processing.py`, `ecg_plot.py`) remain intact and compatible with existing tests and deployments.
