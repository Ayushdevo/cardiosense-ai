import ast
import base64
import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ecg_csv import read_samples
from ecg_plot import render_ecg_plot
from scripts.generate_demo_csv import main as generate_demo_main, write_demo


def _load_image_to_data_uri():
    source = Path(__file__).resolve().parents[1] / "app.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "image_to_data_uri"
    )
    namespace = dict(os=os, Path=Path, io=io, base64=base64, np=np, Image=Image)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["image_to_data_uri"]


class InputValidationHardeningTests(unittest.TestCase):
    def test_csv_rejects_underscore_numeric_literals_in_samples(self):
        for sample in ("1_000", "2_0.5", "1e1_0"):
            with self.subTest(sample=sample):
                with self.assertRaisesRegex(ValueError, "numeric and finite"):
                    read_samples(io.BytesIO(f"MLII\n{sample}\n".encode()))

    def test_csv_reports_utf32_bom_accurately(self):
        for bom in (b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff"):
            with self.subTest(bom=bom):
                with self.assertRaisesRegex(ValueError, "UTF-32"):
                    read_samples(io.BytesIO(bom + b"MLII\n1\n"))

    def test_plot_rejects_non_iterable_or_text_peaks_with_value_error(self):
        for bad_peaks in (None, 0, "01", b"01"):
            with self.subTest(peaks=bad_peaks):
                with self.assertRaisesRegex(ValueError, "valid sample indices"):
                    render_ecg_plot([1.0, 2.0, 3.0], bad_peaks, None)

    def test_image_conversion_rejects_masked_empty_and_unsupported_channels(self):
        convert = _load_image_to_data_uri()
        masked = np.ma.array(
            [[10, 20], [30, 40]],
            mask=[[True, False], [False, False]],
            dtype=np.uint8,
        )
        with self.assertRaisesRegex(ValueError, "masked"):
            convert(masked)
        for bad_array in (
            np.empty((0, 0), dtype=np.uint8),
            np.zeros((2, 2, 1), dtype=np.uint8),
            np.zeros((2, 2, 5), dtype=np.uint8),
        ):
            with self.subTest(shape=bad_array.shape):
                with self.assertRaisesRegex(ValueError, "Unsupported ECG plot format"):
                    convert(bad_array)
        for channels in (2, 3, 4):
            with self.subTest(valid_channels=channels):
                uri = convert(np.zeros((2, 2, channels), dtype=np.uint8))
                self.assertTrue(uri.startswith("data:image/png;base64,"))

    def test_generate_demo_csv_disallows_abbreviated_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "demo.csv"
            with self.assertRaises(SystemExit) as exit_info:
                generate_demo_main([str(output), "--sam", "400"])
            self.assertEqual(exit_info.exception.code, 2)
            self.assertFalse(output.exists())

    def test_write_demo_accepts_string_path(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / "demo.csv")
            write_demo(output, 400)
            samples = read_samples(output)
            self.assertEqual(len(samples), 400)

    def test_image_conversion_accepts_bytearray_and_memoryview(self):
        convert = _load_image_to_data_uri()
        raw = io.BytesIO()
        Image.new("RGB", (2, 2), (10, 20, 30)).save(raw, format="PNG")
        png_bytes = raw.getvalue()
        expected = convert(png_bytes)
        for buffer_obj in (bytearray(png_bytes), memoryview(png_bytes)):
            with self.subTest(kind=type(buffer_obj).__name__):
                self.assertEqual(convert(buffer_obj), expected)
