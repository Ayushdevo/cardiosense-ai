import pytest
import app


def test_missing_plot_path_reports_conversion_error(tmp_path):
    with pytest.raises(ValueError, match="plot file does not exist"):
        app.image_to_data_uri(tmp_path / "missing.png")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1+2j, "bad"])
def test_invalid_pixels_are_not_silently_clipped(value):
    with pytest.raises(ValueError, match="pixels"):
        app.image_to_data_uri([[value]])
