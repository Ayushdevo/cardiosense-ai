import numpy as np

from cardiosense.multilead.axis import estimate_electrical_axis
from cardiosense.multilead.pca_lead import compute_eigen_leads


def test_electrical_axis_and_eigen_leads():
    assert estimate_electrical_axis(np.ones(10), np.ones(10))["classification"] == "normal_axis"
    assert estimate_electrical_axis(np.ones(10), np.full(10, -2.0))["classification"] == "left_axis_deviation"

    rng = np.random.default_rng(1)
    mat = rng.normal(size=(12, 100))
    eig = compute_eigen_leads(mat, n_components=3)
    assert eig["eigen_leads"].shape == (3, 100)
    assert 0.0 < eig["cumulative_variance"] <= 1.0
