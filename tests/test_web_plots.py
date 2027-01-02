import numpy as np
from PIL import Image

from cardiosense.web.plots import (
    render_band_power_chart,
    render_poincare_plot,
    render_reliability_diagram,
)


def test_web_diagnostic_plots():
    p_img = render_poincare_plot(np.array([800.0, 820.0, 790.0, 830.0]))
    b_img = render_band_power_chart({"baseline": 0.1, "qrs_core": 0.7, "muscle_noise": 0.2})
    r_img = render_reliability_diagram(
        [{"mean_confidence": 0.2, "empirical_rate": 0.25}, {"mean_confidence": 0.8, "empirical_rate": 0.78}]
    )
    for img in (p_img, b_img, r_img):
        assert isinstance(img, Image.Image) and img.size[0] > 0
