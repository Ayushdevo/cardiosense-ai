import pytest
import app


def test_missing_plot_path_reports_conversion_error(tmp_path):
    with pytest.raises(ValueError, match="plot file does not exist"):
        app.image_to_data_uri(tmp_path / "missing.png")
