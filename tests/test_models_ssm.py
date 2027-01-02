import numpy as np
import pytest

from cardiosense.models.ssm import BidirectionalSSMBlock, SelectiveSSMBlock


def test_selective_and_bidirectional_ssm_shapes_and_stability():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 16))
    ssm = SelectiveSSMBlock(d_model=16, d_state=8, seed=1)
    y = ssm.forward(x)
    assert y.shape == x.shape
    assert np.isfinite(y).all()

    bi = BidirectionalSSMBlock(d_model=16, d_state=8, seed=2)
    yb = bi.forward(x)
    assert yb.shape == x.shape
    assert np.isfinite(yb).all()
    with pytest.raises(ValueError):
        ssm.forward(np.zeros((10, 4)))
