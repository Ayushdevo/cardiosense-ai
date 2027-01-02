import numpy as np
import pytest

from cardiosense.signal.normalization import (
    clip_outliers_sigma,
    minmax_normalize,
    remove_dc,
    robust_mad_normalize,
    zscore_normalize,
)


def test_zscore_and_remove_dc():
    x = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    assert abs(np.mean(remove_dc(x))) < 1e-12
    z = zscore_normalize(x)
    assert abs(np.mean(z)) < 1e-9
    assert abs(np.std(z) - 1.0) < 1e-9


def test_robust_mad_resists_outlier():
    x = np.array([0.0, 0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 50.0])
    out = robust_mad_normalize(x)
    assert np.median(np.abs(out[:-1])) < 1.0
    clipped = clip_outliers_sigma(x, n_sigma=3.0)
    assert clipped[-1] < 10.0


def test_minmax_normalize_and_validation():
    scaled = minmax_normalize([2.0, 4.0, 6.0], feature_range=(-1.0, 1.0))
    assert np.allclose(scaled, [-1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        minmax_normalize([1.0, 2.0], feature_range=(2.0, 1.0))
    with pytest.raises(ValueError):
        zscore_normalize([5.0, 5.0, 5.0])
