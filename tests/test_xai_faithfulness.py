import numpy as np
import pytest

from cardiosense.xai.faithfulness import deletion_insertion_auc


def test_deletion_insertion_auc_rewards_faithful_attribution():
    x = np.ones(40)

    def linear_prob(batch):
        return np.clip(np.mean(batch[:, :10, 0], axis=1, keepdims=True), 0.0, 1.0)

    good_attr = np.zeros(40)
    good_attr[:10] = 1.0
    bad_attr = np.zeros(40)
    bad_attr[30:] = 1.0

    good = deletion_insertion_auc(linear_prob, x, good_attr, steps=10)
    bad = deletion_insertion_auc(linear_prob, x, bad_attr, steps=10)
    assert good["deletion_auc"] < bad["deletion_auc"]
    assert good["insertion_auc"] > bad["insertion_auc"]
    with pytest.raises(ValueError):
        deletion_insertion_auc(linear_prob, x, good_attr[:5])
