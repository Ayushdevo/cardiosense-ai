"""Structured Model Card generator following Mitchell et al. transparency guidance."""

from __future__ import annotations

from typing import Dict

from cardiosense import __version__
from cardiosense.clinical.schema import SAFETY_DISCLAIMER
from cardiosense.models.registry import list_models


def build_model_card_data() -> Dict[str, object]:
    """Return structured JSON-serializable model card metadata for CardioSense AI."""
    return {
        "model_name": "CardioSense AI",
        "version": __version__,
        "primary_model": "ecg_cnn_model.h5 (1D CNN binary classifier)",
        "intended_use": "Educational demos, signal-processing research, and AI transparency showcase.",
        "out_of_scope_use": [
            "Clinical diagnosis or treatment decisions",
            "Emergency triage or life-critical patient monitoring",
            "Pediatric or unverified wearable hardware without recalibration",
        ],
        "training_data": "MIT-BIH Arrhythmia Database (single-lead MLII segments, legacy CNN checkpoint).",
        "ethical_considerations": [
            "Subgroup performance across age, sex, and acquisition devices requires external validation.",
            "Conformal prediction margins default to conservative proxy thresholds until site calibration.",
            "Input signals are hashed for audit trails; raw recordings are not persisted.",
        ],
        "registered_architectures": [m["id"] for m in list_models()],
        "disclaimer": SAFETY_DISCLAIMER,
    }


def render_model_card_markdown(card: Dict[str, object] | None = None) -> str:
    """Render model card dict into concise Markdown."""
    data = build_model_card_data() if card is None else card
    lines = [
        f"# Model Card — {data['model_name']} (v{data['version']})",
        "",
        f"> **Safety notice:** {data['disclaimer']}",
        "",
        "## Model Details",
        f"- **Active checkpoint:** `{data['primary_model']}`",
        f"- **Intended use:** {data['intended_use']}",
        f"- **Training data:** {data['training_data']}",
        "",
        "## Out-of-Scope Uses",
    ]
    for item in data["out_of_scope_use"]:  # type: ignore[union-attr]
        lines.append(f"- {item}")
    lines.extend(["", "## Ethical & Fairness Considerations"])
    for item in data["ethical_considerations"]:  # type: ignore[union-attr]
        lines.append(f"- {item}")
    lines.extend(["", "## Registered Reference Architectures"])
    for mid in data["registered_architectures"]:  # type: ignore[union-attr]
        lines.append(f"- `{mid}`")
    return "\n".join(lines) + "\n"
