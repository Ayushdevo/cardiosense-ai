import numpy as np

from cardiosense.xai.occlusion import normalize_attribution, occlusion_sensitivity_1d


def test_occlusion_identifies_active_region():
    x = np.zeros(100)
    x[40:60] = 2.0

    def model(batch):
        return np.mean(batch[:, 40:60, 0], axis=1, keepdims=True) / 2.0

    attr = occlusion_sensitivity_1d(model, x, window_size=10, stride=5)
    assert attr.shape == x.shape
    norm = normalize_attribution(attr, absolute=True)
    assert np.mean(norm[40:60]) > np.mean(norm[:20]) * 5.0
