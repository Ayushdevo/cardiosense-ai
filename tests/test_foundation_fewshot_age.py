import numpy as np

from cardiosense.foundation.ecg_age import compute_ecg_age_gap
from cardiosense.foundation.embedding_bank import EmbeddingBank
from cardiosense.foundation.fewshot import PrototypeClassifier


def test_fewshot_retrieval_and_ecg_age():
    clf = PrototypeClassifier(temperature=0.1).fit(
        {
            "sinus": np.array([[1.0, 0.0], [0.9, 0.1]]),
            "afib": np.array([[0.0, 1.0], [0.1, 0.9]]),
        }
    )
    assert clf.predict(np.array([0.95, 0.05])) == "sinus"
    assert clf.predict_proba(np.array([0.05, 0.95]))["afib"] > 0.9

    bank = EmbeddingBank()
    bank.add("r1", np.array([1.0, 0.0]), {"label": "sinus"})
    bank.add("r2", np.array([0.0, 1.0]), {"label": "afib"})
    hits = bank.search(np.array([0.98, 0.02]), top_k=1)
    assert hits[0]["record_id"] == "r1"

    gap = compute_ecg_age_gap(50.0, 58.5)
    assert gap["ecg_age_gap_years"] == 8.5
    assert gap["interpretation"] == "accelerated_cardiac_age_marker"
