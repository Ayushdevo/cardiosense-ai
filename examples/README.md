# CardioSense AI v2 — Runnable Examples

All examples run locally using synthetic data (no personal ECG recordings required):

- `python -m examples.quickstart_pipeline` — End-to-end signal quality, denoising, HRV, conformal uncertainty, XAI, clinical report, and FHIR R4 export.
- `python -m examples.ssm_vs_transformer_scaling` — Compares analytical FLOP scaling of quadratic Transformers vs linear Selective SSMs (`ECG-Mamba`).
- `python -m examples.foundation_clip_fewshot` — Demonstrates contrastive InfoNCE (`ECG-CLIP`), few-shot prototypes, and cosine retrieval.
- `python -m examples.multilead_analysis` — Einthoven/Goldberger lead derivations, consistency check, electrical axis, and SVD eigen-leads.
- `python -m examples.conformal_safety_gate` — Split conformal prediction, deferral policy, and adaptive conformal tracking (ACI).
- `python -m examples.federated_privacy_demo` — FedAvg + differential privacy + secure aggregation + PHI metadata scrubbing.
