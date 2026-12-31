import unittest

import numpy as np
from ecg_processing import prepare_signal


class NearConstantSignalTest(unittest.TestCase):
    def test_adjacent_representable_samples_have_zero_mean_and_unit_variance(self):
        for direction in (1.0, -1.0):
            signal = direction * np.array([np.nextafter(1., 0.), 1.])
            segment, full = prepare_signal(signal, 2)
            np.testing.assert_allclose(full.mean(), 0., atol=1e-12)
            np.testing.assert_allclose(full.std(), 1.)
            np.testing.assert_allclose(segment.ravel(), full)

    def test_adjacent_small_finite_samples_stay_centered(self):
        lower = 1e-300
        upper = np.nextafter(lower, np.inf)
        signal = np.array([lower, upper] * 4)
        segment, full = prepare_signal(signal, len(signal))
        np.testing.assert_allclose(full, [-1., 1.] * 4)
        np.testing.assert_allclose(segment[0, :, 0], full)
        self.assertAlmostEqual(float(full.mean()), 0.0)
        self.assertAlmostEqual(float(full.std()), 1.0)
