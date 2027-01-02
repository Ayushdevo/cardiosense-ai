"""Example demonstrating ECG-CLIP contrastive alignment and few-shot prototype search."""

from __future__ import annotations

import numpy as np

from cardiosense.foundation import EmbeddingBank, PrototypeClassifier, clip_infonce_loss


def main() -> None:
    rng = np.random.default_rng(3)
    ecg = np.eye(4) + rng.normal(0.0, 0.05, size=(4, 4))
    text = np.eye(4) + rng.normal(0.0, 0.05, size=(4, 4))
    print("InfoNCE loss (aligned):", round(clip_infonce_loss(ecg, text, temperature=0.1), 4))
    print("InfoNCE loss (shuffled):", round(clip_infonce_loss(ecg, text[::-1], temperature=0.1), 4))

    clf = PrototypeClassifier(temperature=0.1).fit(
        {"normal_sinus": ecg[:2], "atrial_fibrillation": ecg[2:]}
    )
    print("Few-shot probs:", clf.predict_proba(ecg[0]))

    bank = EmbeddingBank()
    for idx, vec in enumerate(ecg):
        bank.add(f"case_{idx}", vec, {"cohort": "synthetic_demo"})
    print("Top-2 similar:", bank.search(ecg[1], top_k=2))


if __name__ == "__main__":
    main()
