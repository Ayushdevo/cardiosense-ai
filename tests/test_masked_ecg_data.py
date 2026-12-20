import unittest
import numpy as np
from ecg_processing import prepare_signal,binary_probability


class MaskedEcgDataTest(unittest.TestCase):
    def test_masked_sample_is_not_treated_as_measured_ecg(self):
        with self.assertRaises(ValueError):
            prepare_signal(np.ma.array([1., 2., 3.], mask=[False, True, False]), 2)
        segment,_ = prepare_signal(np.ma.array([1.,2.],mask=False), 2)
        np.testing.assert_allclose(segment.ravel(),[-1.,1.])

    def test_masked_inference_is_not_a_probability(self):
        with self.assertRaisesRegex(ValueError, 'unmasked'):
            binary_probability(np.ma.array([[.97]],mask=True))
        self.assertEqual(binary_probability(np.ma.array([[.97]],mask=False)), .97)
