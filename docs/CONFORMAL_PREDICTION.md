# Conformal Prediction & Uncertainty Quantification

Medical AI systems must know *when they do not know*. `cardiosense.uncertainty` provides:

- **Temperature Scaling & Calibration (`calibration.py`)**: Fits scalar temperature $T$ minimizing NLL, plus ECE, MCE, Brier score, and reliability-diagram bins.
- **Split Conformal Prediction (`conformal.py`)**: Finite-sample, distribution-free prediction sets guaranteeing marginal coverage $\ge 1 - \alpha$ under exchangeability. Borderline cases return `{"Normal", "Abnormal"}` to trigger human review.
- **Adaptive Conformal Inference (`adaptive_conformal.py`)**: Gibbs-Candès online $\alpha_t$ updates maintaining target coverage under streaming shift.
- **MC Dropout (`mc_dropout.py`)**: Predictive entropy and mutual information separating aleatoric and epistemic uncertainty.
- **Out-of-Distribution Detection (`ood.py`)**: Regularized Mahalanobis distance flagging atypical ECG feature vectors.
- **Selective Prediction (`selective.py`)**: Risk-coverage curves and defer-to-clinician gating policies.

> Note: Prior to calibration on a held-out clinical cohort, the live API uses a conservative proxy margin (`q_hat = 0.55`).
