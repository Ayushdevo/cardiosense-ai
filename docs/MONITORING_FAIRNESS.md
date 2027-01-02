# Drift Monitoring, Fairness & Governance

Production AI requires continuous oversight after deployment. `cardiosense.monitoring` includes:

- **Drift Detection (`drift.py`)**: Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov test comparing reference and live distributions.
- **Telemetry Buffer (`telemetry.py`)**: Thread-safe bounded ring buffer tracking abnormal rate, deferral rate, mean SQI, and p50/p95 latency.
- **Fairness Diagnostics (`fairness.py`)**: Per-subgroup TPR/FPR rates and equalized-odds disparity gap.
- **Operational Alerts (`alerts.py`)**: Rules flagging `LOW_SQI`, `HIGH_DEFERRAL`, and `HIGH_LATENCY`.
- **Schema Contracts (`schema_contract.py`)**: Validates shape, finiteness, length, and sampling-rate bounds.
- **Model Card Generator (`model_card.py`)**: Produces JSON and Markdown transparency cards.
