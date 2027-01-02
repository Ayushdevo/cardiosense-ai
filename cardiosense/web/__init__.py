"""Web UI templates, v2 REST API blueprint, and diagnostic plot renderers."""

from __future__ import annotations

from cardiosense.web.plots import (
    render_band_power_chart,
    render_poincare_plot,
    render_reliability_diagram,
)
from cardiosense.web.routes import create_api_v2_blueprint
from cardiosense.web.templates import DASHBOARD_HTML

__all__ = [
    "DASHBOARD_HTML",
    "create_api_v2_blueprint",
    "render_band_power_chart",
    "render_poincare_plot",
    "render_reliability_diagram",
]
