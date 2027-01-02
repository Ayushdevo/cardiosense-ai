# Agentic Clinical Copilot & API v3 (v3.0)

`cardiosense.agent.run_agentic_ecg_copilot` orchestrates an explicit, auditable tool-calling workflow:

1. `run_analysis_pipeline` — SQI gate, denoising, HRV/morphology, CNN inference, XAI, triage, audit hash.
2. `deliberate_on_ecg` — Adaptive test-time compute escalation and PRM step verification.
3. `compare_longitudinal_ecgs` — Optional baseline comparison against a prior ECG analysis.
4. `draft_ehr_trigger_and_fhir` — Emits a non-binding draft HL7 FHIR R4 `ServiceRequest` (`status: draft`, `intent: proposal`) and `Bundle` when human review or re-acquisition is needed.

### API v3 Endpoints
- `GET /api/v3/frontier` — Lists v3 capabilities, synthesis profiles, and research screening pathways (`omi_triage_bridge`, `lvsd_screening`, `cardiac_amyloidosis`, `pulmonary_hypertension`).
- `POST /api/v3/synthesize` — Generates synthetic parametric ECG waveforms.
- `POST /api/v3/compare` — Compares prior vs current ECG metric JSON objects.
- `POST /api/v3/reason` — Runs the full agentic deliberative copilot on an uploaded CSV.
