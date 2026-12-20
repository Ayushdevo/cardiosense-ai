import io
import unittest
from ecg_csv import read_samples


class NumericFallbackHeaderTest(unittest.TestCase):
    def test_index_with_numeric_header_is_not_a_named_lead(self):
        with self.assertRaisesRegex(ValueError, "No ECG lead column"):
            read_samples(io.BytesIO(b"time,0.25\n0,1\n1,2\n"))

    def test_numeric_metadata_does_not_hide_named_lead(self):
        self.assertEqual(read_samples(io.BytesIO(b"time,0.25,channel\n0,9,1\n1,8,2\n")), [1., 2.])
