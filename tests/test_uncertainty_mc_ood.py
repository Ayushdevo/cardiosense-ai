import numpy as np

from cardiosense.uncertainty.mc_dropout import binary_entropy, mc_dropout_summary, run_mc_dropout
from cardiosense.uncertainty.ood import FeatureOODDetector


def test_mc_dropout_and_ood():
    assert abs(binary_entropy(0.5) - 1.0) < 1e-6
    summary = mc_dropout_summary(np.array([0.2, 0.8, 0.2, 0.8]))
    assert summary["mutual_information_bits"] > 0.1
    assert summary["std_probability"] > 0.2

    rng = np.random.default_rng(1)
    mc = run_mc_dropout(lambda _: np.array([[float(rng.uniform(0.6, 0.8))]]), np.zeros((1, 4, 1)), n_passes=10)
    assert mc["n_passes"] == 10

    normal = rng.normal(0.0, 1.0, size=(80, 4))
    det = FeatureOODDetector().fit(normal, quantile=0.95)
    assert det.score(np.zeros(4))["is_ood"] is False
    assert det.score(np.array([10.0, 10.0, -8.0, 7.0]))["is_ood"] is True
