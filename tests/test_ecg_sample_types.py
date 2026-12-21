import unittest
import numpy as np
from ecg_processing import prepare_signal

class ECGSampleTypeTests(unittest.TestCase):
    def test_text_and_booleans_are_not_measurements(self):
        for value in ([True, 2], [1.0, np.bool_(False)], ["1", "2"], np.array([True, False])):
            with self.subTest(value=value), self.assertRaises(ValueError):
                prepare_signal(value, 2)
        segment, waveform = prepare_signal([1, 2], 2)
        self.assertEqual(segment.shape, (1, 2, 1))
        np.testing.assert_allclose(waveform, [-1, 1])
