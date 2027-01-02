# Explainable AI (XAI) in CardioSense AI

Black-box risk scores are insufficient for clinical trust. CardioSense AI v2 implements complementary "glass-box" attribution methods under `cardiosense.xai`:

- **1D Occlusion Sensitivity (`occlusion.py`)**: Model-agnostic sliding-window masking measuring exact drop in predicted abnormality probability.
- **Integrated Gradients (`gradients.py`)**: Axiomatic path-integrated attribution between baseline and ECG waveform (midpoint Riemann rule).
- **Input × Gradient & SmoothGrad (`gradients.py`)**: Noise-averaged local saliency reducing gradient jitter.
- **Faithfulness (`faithfulness.py`)**: Deletion AUC (lower is better) and Insertion AUC (higher is better) verifying that highlighted intervals actually drive model predictions.
- **Counterfactuals (`counterfactual.py`)**: Finds the minimal contiguous segment attenuation needed to flip the decision boundary.
- **Attribution Consensus (`consensus.py`)**: Spearman rank correlation and top-20% Jaccard overlap across explanation methods.
- **Clinical Mapping (`clinical_mapping.py`)**: Aggregates saliency mass onto QRS neighborhoods, ST-T segments, and P-wave/baseline intervals.
