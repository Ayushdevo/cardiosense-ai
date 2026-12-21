import unittest
from unittest.mock import patch
from scripts.check_ecg_csv import main
from ecg_csv import MAX_SAMPLES

class WindowCapacityTests(unittest.TestCase):
    def test_impossible_window_is_rejected_before_loading_data(self):
        with patch("scripts.check_ecg_csv.read_samples") as reader:
            with self.assertRaises(SystemExit) as exit_context:
                main(["unused.csv", "--min-samples", str(MAX_SAMPLES + 1)])
            self.assertEqual(exit_context.exception.code, 2)
            reader.assert_not_called()
