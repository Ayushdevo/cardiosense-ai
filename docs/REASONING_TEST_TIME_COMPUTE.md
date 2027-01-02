# Test-Time Compute & Process-Reward Verification (v3.0)

Frontier clinical AI scales **inference-time compute** rather than treating every recording identically:

- **Adaptive Compute Allocation (`cardiosense.reasoning.deliberation`)**:
  - Clean, decisive low-risk ECGs take the `fast_path` (1 view).
  - Moderate uncertainty / positive flags run `standard_verification` (3 views).
  - Borderline probabilities or noisy signals trigger `deep_deliberation` (up to 5 denoised & shifted temporal views).
- **Process-Reward Model (PRM) Verifier (`cardiosense.reasoning.prm`)**:
  Scores each reasoning checkpoint: signal quality gate, beat detection support, uncertainty-calibration consistency, XAI faithfulness drop, and mandatory safety disclaimer.
- **Longitudinal Trajectory Comparator (`cardiosense.reasoning.longitudinal`)**:
  Compares current ECG metrics (heart rate, abnormality probability, QRS, QTc) against a prior baseline to flag escalating risk or notable shifts.
