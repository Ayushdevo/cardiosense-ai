import io
from PIL import Image

from cardiosense.multilead.parser import read_multilead_csv
from cardiosense.multilead.plot_grid import render_multilead_strip


def test_read_multilead_csv_and_render_strip():
    csv_text = "time,I,II,V1\n0.0,0.1,0.2,-0.1\n0.004,0.3,0.4,-0.2\n0.008,0.2,0.5,-0.15\n"
    leads = read_multilead_csv(io.StringIO(csv_text))
    assert set(leads.keys()) == {"I", "II", "V1"}
    assert len(leads["II"]) == 3
    img = render_multilead_strip(leads, max_samples=3)
    assert isinstance(img, Image.Image) and img.size[0] > 0
