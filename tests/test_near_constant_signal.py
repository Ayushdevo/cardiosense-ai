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
