import numpy as np

from cardiosense.xai.consensus import attribution_consensus
from cardiosense.xai.counterfactual import find_counterfactual_segment


def test_counterfactual_and_consensus():
    x = np.ones(50)

    def pred(batch):
        return np.clip(np.mean(batch[:, :5, 0], axis=1, keepdims=True), 0.0, 1.0)

    cf = find_counterfactual_segment(pred, x, target_threshold=0.5, n_segments=10)
    assert cf["flipped"] is True and cf["segment_start"] == 0

    a = np.linspace(0.0, 1.0, 20)
    agree = attribution_consensus(a, a * 2.0)
    assert agree["spearman_rho"] == 1.0 and agree["top20_jaccard"] == 1.0
