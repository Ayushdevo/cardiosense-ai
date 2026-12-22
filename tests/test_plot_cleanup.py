import unittest
from unittest.mock import Mock, patch
from ecg_plot import render_ecg_plot

class PlotCleanupTests(unittest.TestCase):
    def test_cleanup_after_early_setup_or_layout_error(self):
        for method in ("subplots", "tight_layout"):
            figure = Mock()
            getattr(figure, method).side_effect = RuntimeError("render failed")
            with patch("ecg_plot.Figure", return_value=figure):
                with self.assertRaisesRegex(RuntimeError, "render failed"):
                    render_ecg_plot([1,2,3], [], None)
            figure.clear.assert_called_once()
