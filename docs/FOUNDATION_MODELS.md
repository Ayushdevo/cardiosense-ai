# Self-Supervised & Multimodal ECG Foundation Toolkit

General-purpose ECG foundation models (e.g., ECGFounder, ECG-CLIP) learn transferable physiological representations from unlabeled waveforms paired with clinical text. `cardiosense.foundation` provides:

- **SSL Augmentations (`augmentations.py`)**: Baseline wander, Gaussian noise, amplitude scaling, time masking, polarity flip, and random lead dropout.
- **Masked Autoencoding (`mae.py`)**: Patch masking and masked-only MSE reconstruction objective (`MAE-1D`).
- **Contrastive Alignment (`clip.py`)**: Symmetric InfoNCE loss over paired ECG and text embeddings.
- **Few-Shot Prototypes (`fewshot.py`)**: Nearest-centroid cosine classifier adapting from a handful of labeled examples.
- **Embedding Retrieval Bank (`embedding_bank.py`)**: Cosine similarity search for case retrieval.
- **Quantile Tokenizer (`tokenizer.py`)**: Discretizes continuous waveforms into symbolic token IDs.
- **Clinical Prompt Builder (`prompt_templates.py`)**: Formats grounded, non-diagnostic ECG summaries for multimodal LLM research.
- **ECG-Age Gap (`ecg_age.py`)**: Research utility quantifying predicted vs chronological cardiac age gap.
