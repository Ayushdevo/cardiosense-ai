import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from scripts.check_ecg_csv import main


class ECGWindowCheckTest(unittest.TestCase):
    def run_check(self, samples):
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "ecg.csv"
            recording.write_text("MLII\n" + "\n".join(map(str, samples)) + "\n")
            return main([str(recording), "--min-samples", "4"])

    def test_rejects_flat_model_window_despite_variation_later(self):
        with contextlib.redirect_stderr(io.StringIO()) as error:
            with self.assertRaises(SystemExit) as exit_info:
                self.run_check([1, 1, 1, 1, 2, 3])
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn("model window", error.getvalue())

    def test_accepts_varying_model_window(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.run_check([1, 2, 1, 1, 1]), 0)
