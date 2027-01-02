import numpy as np

from cardiosense.multilead.attention_pool import CrossLeadAttentionPool
from cardiosense.multilead.consistency import check_einthoven_consistency
from cardiosense.multilead.leads import derive_limb_leads, expand_to_6_limb_leads


def test_einthoven_derivation_and_consistency():
    t = np.linspace(0, 4, 200)
    l1 = np.sin(2 * np.pi * t)
    l2 = 0.7 * np.sin(2 * np.pi * t + 0.5)
    limb = derive_limb_leads(l1, l2)
    assert np.allclose(limb["I"] + limb["III"], limb["II"])
    assert np.allclose(limb["aVR"] + limb["aVL"] + limb["aVF"], 0.0)
    report = check_einthoven_consistency(limb)
    assert report["einthoven_consistent"] is True
    assert report["goldberger_consistent"] is True

    expanded = expand_to_6_limb_leads({"I": l1, "II": l2})
    assert "aVF" in expanded

    pool = CrossLeadAttentionPool(n_features=8)
    vec, weights = pool.forward(np.ones((6, 8)))
    assert vec.shape == (8,) and abs(float(np.sum(weights)) - 1.0) < 1e-6
