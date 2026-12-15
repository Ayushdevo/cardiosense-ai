"""Test image conversion without loading the TensorFlow model."""
import ast
import base64
import io
import os
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

source = Path(__file__).resolve().parents[1] / "app.py"
tree = ast.parse(source.read_text())
function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "image_to_data_uri")
namespace = dict(os=os, Path=Path, io=io, base64=base64, np=np, Image=Image)
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
convert = namespace["image_to_data_uri"]

@pytest.mark.parametrize("format", ["JPEG", "GIF", "PNG", "WEBP"])
@pytest.mark.parametrize("as_path", [False, True])
def test_encoded_images_are_real_png(format, as_path, tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (3, 2), "red").save(buffer, format=format)
    value = buffer.getvalue()
    if as_path:
        path = tmp_path / "plot.dat"
        path.write_bytes(value)
        value = path
    uri = convert(value)
    assert uri.startswith("data:image/png;base64,")
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
        assert image.format == "PNG"
        assert image.size == (3, 2)

def test_cmyk_pil_image_can_be_rendered():
    uri = convert(Image.new("CMYK", (3, 2)))
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
        assert image.format == "PNG"
        assert image.size == (3, 2)
