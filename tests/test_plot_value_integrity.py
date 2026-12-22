import unittest
import numpy as np
from ecg_plot import render_ecg_plot

class PlotValueIntegrityTests(unittest.TestCase):
    def test_coerced_booleans_rejected(self):
        for invalid in ([True, 1.5], (np.bool_(False), 2)):
            with self.assertRaisesRegex(ValueError, "boolean"):
                render_ecg_plot(invalid, [], None)

    def test_masked_peaks_rejected(self):
        with self.assertRaisesRegex(ValueError, "masked"):
            render_ecg_plot([1,2,3], np.ma.array([0,1], mask=[True,False]), None)
        image = render_ecg_plot([1,2,3], np.ma.array([0,1], mask=False), None)
        self.assertGreater(image.width, 0)
