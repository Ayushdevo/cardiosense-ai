import unittest
import numpy as np
from ecg_plot import render_ecg_plot

class PlotInputTests(unittest.TestCase):
    def test_bad_samples_and_peak_indices_fail_with_clear_errors(self):
        for signal, peaks, bpm in (([1, float("nan")], [], 70), ([1, 2], [0.5], 70),
                                   ([1, 2], [-1], 70), ([1, 2], [], float("inf"))):
            with self.subTest(signal=signal, peaks=peaks, bpm=bpm), self.assertRaises(ValueError):
                render_ecg_plot(signal, peaks, bpm)
        image = render_ecg_plot(np.arange(600), [1, 501], 70)
        self.assertGreater(image.width, image.height)
