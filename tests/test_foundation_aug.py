import numpy as np

from cardiosense.foundation.augmentations import (
    add_baseline_wander,
    add_gaussian_noise,
    polarity_flip,
    random_amplitude_scale,
    random_lead_dropout,
    random_time_mask,
)


def test_ecg_augmentations():
    rng = np.random.default_rng(0)
    x = np.sin(np.linspace(0, 12, 200))
    assert add_gaussian_noise(x, 0.05, rng=rng).shape == x.shape
    assert add_baseline_wander(x, 100.0, amplitude=0.2).shape == x.shape
    assert random_amplitude_scale(x, rng=rng).shape == x.shape
    masked = random_time_mask(x, max_ratio=0.1, rng=rng)
    assert np.count_nonzero(masked == 0.0) >= 1
    assert np.allclose(polarity_flip(x), -x)

    ml = np.ones((12, 50))
    dropped = random_lead_dropout(ml, drop_prob=0.95, rng=rng)
    assert np.sum(np.any(dropped != 0.0, axis=1)) >= 1
