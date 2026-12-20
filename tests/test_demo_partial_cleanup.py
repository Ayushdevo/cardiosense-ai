import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from scripts.generate_demo_csv import write_demo


class DemoPartialCleanupTest(unittest.TestCase):
    def test_partial_recording_is_removed_without_overwriting_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'demo.csv'
            writer = Mock()
            writer.writerow.side_effect = OSError('disk full')
            with patch('scripts.generate_demo_csv.csv.writer', return_value=writer):
                with self.assertRaisesRegex(OSError,'disk full'):
                    write_demo(path,400)
            self.assertFalse(path.exists())
            path.write_text('previous')
            with self.assertRaises(FileExistsError):
                write_demo(path,400)
            self.assertEqual(path.read_text(),'previous')
