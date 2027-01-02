# ❤️ CardioSense AI v3

### Frontier Explainable, Deliberative & Uncertainty-Aware ECG AI Toolkit

[![CI](https://github.com/Ayushdevo/cardiosense-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/Ayushdevo/cardiosense-ai/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.9%20%7C%203.11%20%7C%203.12-blue)
![Version](https://img.shields.io/badge/version-3.0.0-0ea5e9)
![HL7 FHIR](https://img.shields.io/badge/interop-FHIR%20R4-22c55e)

CardioSense AI analyzes uploaded ECG CSV signals using a Convolutional Neural Network (`ecg_cnn_model.h5`) and now ships a modular **v2.0 AI architecture** showcasing modern developments in cardiac AI: explainability (XAI), conformal uncertainty quantification, signal-quality gating, HRV/morphology analytics, reference Selective State-Space (Mamba) & RoPE-Transformer models, foundation-model primitives, multi-lead processing, edge quantization, federated learning with differential privacy, drift/fairness monitoring, and HL7 FHIR R4 interoperability.

> **⚠️ Safety Disclaimer:** Educational and research use only. CardioSense AI is **not** a medical device and cannot diagnose, treat, or exclude any heart condition. Reference next-gen architectures are untrained architectural demonstrations, and conformal margins default to conservative proxies until site-specific cohort calibration.

---

## ✨ What's New in v3.0 (Late-2026 / 2027 Frontier)

| Pillar | Highlights | Guide |
| --- | --- | --- |
| **Test-Time Compute & PRM** | Adaptive compute allocation (`fast_path` → `deep_deliberation`), multi-view consensus, Process-Reward step verification, longitudinal trajectory diffs | [`docs/REASONING_TEST_TIME_COMPUTE.md`](docs/REASONING_TEST_TIME_COMPUTE.md) |
| **Mamba-2 SSD, xLSTM, GQA & MLA** | Semiseparable SSD matrix duality, stabilized exponential-gated `sLSTM`/`mLSTM`, windowed GQA, latent KV MLA, and `ConvNeXt → SSD → GQA` hybrid block | [`docs/MAMBA2_XLSTM_MLA.md`](docs/MAMBA2_XLSTM_MLA.md) |
| **Flow Matching & Diffusion** | OT Conditional Flow Matching (Euler/RK2 midpoint ODEs), cosine DDPM/DDIM reverse step, 7-profile parametric ECG synthesizer, MMD² & privacy NN check | [`docs/FLOW_MATCHING_DIFFUSION.md`](docs/FLOW_MATCHING_DIFFUSION.md) |
| **Agentic Copilot & API v3** | Stateful tool-calling loop, draft FHIR R4 `ServiceRequest` EHR trigger, structural/systemic screening concepts, `/api/v3/{frontier,synthesize,compare,reason}` | [`docs/CLINICAL_AGENTS_V3.md`](docs/CLINICAL_AGENTS_V3.md) |

---

## 🚀 Foundation Capabilities (v2.0)

| Pillar | Highlights | Module / Guide |
| --- | --- | --- |
| **Signal Conditioning** | Zero-phase Butterworth bandpass/HP/LP, 50/60 Hz notch, median baseline, Savitzky-Golay, polyphase resampling, MAD normalization, Welch PSD, Ricker CWT wavelets, presets | `cardiosense.signal` |
| **Signal Quality Gate** | Composite SQI (0–1), SNR, kurtosis/skewness, drift, EMG noise, flatline/saturation, jump discontinuities, polarity check, rolling timeline, noise simulators | `cardiosense.quality` |
| **HRV & Morphology** | Pan-Tompkins QRS detector, ectopic RR filter, time/frequency (Lomb-Scargle)/nonlinear (Poincare, Sample Entropy) HRV, PR/QRS/QT/QTc heuristics, morphology correlation | `cardiosense.hrv` |
| **Explainable AI (XAI)** | 1D Occlusion Sensitivity, Integrated Gradients, Input×Grad, SmoothGrad, deletion/insertion AUC faithfulness, counterfactual search, consensus, heatmap overlays | [`docs/EXPLAINABILITY.md`](docs/EXPLAINABILITY.md) |
| **Conformal Uncertainty** | Temperature scaling, ECE/MCE/Brier, split & adaptive conformal prediction, MC Dropout entropy/MI, Mahalanobis OOD detector, deep ensemble disagreement, abstention policy | [`docs/CONFORMAL_PREDICTION.md`](docs/CONFORMAL_PREDICTION.md) |
| **Next-Gen Architectures** | Reference Selective/Bidirectional SSM (`ECG-Mamba` style), 1D Patch Embed + RoPE, SwiGLU Transformer, ConvNeXt-1D, Sparse Top-K MoE, LoRA adapter, KV-cache, Keras SE-ResNet1D/Transformer/Conv-BiGRU builders, FLOPs | [`docs/STATE_SPACE_MODELS.md`](docs/STATE_SPACE_MODELS.md) |
| **Foundation Toolkit** | SSL augmentations, MAE-1D masking/loss, ECG-CLIP InfoNCE loss, few-shot prototypes, embedding retrieval bank, quantile tokenizer, LLM prompt builder, ECG-Age gap | [`docs/FOUNDATION_MODELS.md`](docs/FOUNDATION_MODELS.md) |
| **Multi-Lead ECG** | 12-lead derivations, Einthoven/Goldberger checks, multi-lead CSV parser, QRS electrical axis, SVD eigen-leads, cross-lead attention pooling, stacked strip plots | [`docs/MULTILEAD_ECG.md`](docs/MULTILEAD_ECG.md) |
| **Edge AI & Compression** | Symmetric/affine INT8 quantization, SQNR error metrics, pruning, distillation loss, latency benchmarks, TFLite export helper, edge manifests | [`docs/EDGE_DEPLOYMENT.md`](docs/EDGE_DEPLOYMENT.md) |
| **Federated & Privacy** | FedAvg/FedProx, L2 clipping, DP Gaussian noise, privacy accountant, pairwise secure aggregation demo, PHI metadata scrubber | [`docs/FEDERATED_LEARNING.md`](docs/FEDERATED_LEARNING.md) |
| **Clinical & FHIR R4** | Safety-first triage tiering, grounded narrative summaries, HL7 FHIR R4 `Bundle` (`Observation` + `DiagnosticReport` with LOINC codes), SHA-256 PHI-free audit records | [`docs/FHIR_INTEGRATION.md`](docs/FHIR_INTEGRATION.md) |
| **Monitoring & Fairness** | PSI/KS drift detection, thread-safe telemetry ring buffer, subgroup TPR/FPR parity & equalized odds gap, operational alerts, schema contracts, Model Card generator | [`docs/MONITORING_FAIRNESS.md`](docs/MONITORING_FAIRNESS.md) |
| **Agentic Pipeline & UI** | Auditable step-by-step pipeline with timing traces & reflection checks, REST API v2 (`/api/v2/*`), and modern `/dashboard` research studio UI | [`docs/API_V2.md`](docs/API_V2.md) |

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the Mermaid pipeline diagram and [`MODEL_CARD.md`](MODEL_CARD.md) for transparency details.

---

## ⚙️ Quickstart (Local)

```bash
git clone https://github.com/Ayushdevo/cardiosense-ai.git
cd cardiosense-ai
pip install -r requirements-dev.txt
python app.py
```

- Classic Upload UI: `http://127.0.0.1:8000/`
- **v2 Research Studio Dashboard:** `http://127.0.0.1:8000/dashboard`
- REST API v2 docs: [`docs/API_V2.md`](docs/API_V2.md)

### Docker
```bash
docker build -t cardiosense-ai:v2 .
docker run -p 8000:8000 cardiosense-ai:v2
```

---

## 🧪 CLI Toolkit (`scripts/`)

```bash
# 1. Generate synthetic ECG (no personal data)
python scripts/generate_demo_csv.py demo.csv
# 2. Run basic CSV preflight (supports --sampling-rate and --json summary stats)
python -m scripts.check_ecg_csv demo.csv --sampling-rate 360 --json

# 3. Run full v2 analysis pipeline (with XAI + FHIR R4 bundle)
python -m scripts.analyze_ecg_cli demo.csv --no-model --include-xai --include-fhir

# 4. Benchmark reference SSM, Transformer, MoE, and LoRA blocks
python -m scripts.benchmark_models --seq-len 400 --runs 5

# 5. Evaluate split conformal prediction coverage
python -m scripts.evaluate_conformal --samples 500 --alpha 0.10

# 6. Simulate differentially private federated learning
python -m scripts.simulate_federated --rounds 5 --clients 4

# 7. INT8 quantization & magnitude pruning demo
python -m scripts.quantize_demo --sparsity 0.5

# 8. Distribution drift check (PSI & KS-test)
python -m scripts.drift_check --shift 0.8

# 9. Generate Model Card
python -m scripts.generate_model_card --format markdown
```

---

## 🔌 HTTP API

Legacy endpoints remain 100% backwards-compatible:
- `GET /` — Classic HTML upload form
- `POST /analyze` — HTML analysis response
- `POST /api/analyze` — JSON response (`result`, `confidence`, `heart_rate`, `advice`, `plot`)
- `GET /api/health` — Returns `{"status": "ok", "model_loaded": true}` when ready

New **v2 API endpoints**:
- `GET /api/v2/capabilities`
- `GET /api/v2/models`
- `GET /api/v2/model-card`
- `GET /api/v2/metrics`
- `POST /api/v2/quality`
- `POST /api/v2/analyze` (`denoise_preset`, `include_xai`, `include_fhir`, `sampling_rate_hz`)
- `POST /api/v2/fhir`

---

## 🔧 Configuration

Shared defaults live in `config.py` (`CardioSenseConfig` / `DEFAULT_CONFIG`), including sampling rate (`360.0` Hz), sample limits (`400`–`216000`), max upload size (`10` MB), decision threshold (`0.5`), peak detection parameters, and plot styling. `config.load_config()` accepts `CARDIOSENSE_*` environment overrides (`CARDIOSENSE_SAMPLING_RATE_HZ`, `CARDIOSENSE_MAX_SAMPLES`, `CARDIOSENSE_MIN_SAMPLES`, `CARDIOSENSE_MAX_UPLOAD_BYTES`, `CARDIOSENSE_DECISION_THRESHOLD`, `CARDIOSENSE_PEAK_DISTANCE`, `CARDIOSENSE_PEAK_HEIGHT`, `CARDIOSENSE_PLOT_WINDOW_SAMPLES`, `CARDIOSENSE_HOST`, `PORT`, `CARDIOSENSE_FORCE_CPU`, and `TF_CPP_MIN_LOG_LEVEL`).

---

## ✅ Tests & CI

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests verify signal filtering, SQI grading, QRS/HRV/morphology, XAI occlusion/IG/faithfulness, conformal coverage guarantees, SSM/Transformer/MoE/LoRA/ConvNeXt blocks, foundation SSL objectives, multi-lead consistency, edge quantization, federated DP accounting, FHIR R4 export, drift/fairness monitoring, Flask API v2, and all legacy regression contracts.

---

## 🌐 Deployment (Render)

Start Command (single worker keeps one copy of TensorFlow CNN in memory):
```
gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 app:app
```
Live demo: https://cardiosense-ai-i.onrender.com

---

## 👨‍💻 Author

**Ayush Tiwari** — ECE + AI | IIT Guwahati

---

## 📄 Governance
- [`SECURITY.md`](SECURITY.md) · [`PRIVACY.md`](PRIVACY.md) · [`MODEL_CARD.md`](MODEL_CARD.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CITATION.cff`](CITATION.cff)
