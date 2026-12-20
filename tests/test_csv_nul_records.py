import io
import unittest
from ecg_csv import read_samples


class CsvNulRecordsTest(unittest.TestCase):
    def test_corrupt_metadata_record_is_rejected(self):
        for raw in (b"MLII,note\n1,ok\x00bad\n", b"MLII,note\n1\x00,ok\n"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "NUL"):
                read_samples(io.BytesIO(raw))

    def test_legitimate_metadata_remains_supported(self):
        self.assertEqual(read_samples(io.BytesIO(b'MLII,note\n1,"ok, good"\n')), [1.])
