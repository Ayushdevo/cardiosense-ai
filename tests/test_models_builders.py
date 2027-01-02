import numpy as np
import pytest

from cardiosense.models.builders import (
    build_ecg_transformer,
    build_hybrid_conv_gru,
    build_se_resnet1d,
)
from cardiosense.models.registry import get_model_spec, list_models


def test_model_registry_metadata():
    models = list_models()
    assert len(models) >= 5
    spec = get_model_spec("ecg_mamba_ssm")
    assert spec.complexity == "O(L)"
    with pytest.raises(KeyError):
        get_model_spec("nonexistent_model")


def test_keras_reference_builders_forward_pass():
    pytest.importorskip("tensorflow")
    x = np.zeros((2, 400, 1), dtype=np.float32)
    for builder in (build_se_resnet1d, build_ecg_transformer, build_hybrid_conv_gru):
        model = builder(input_length=400, n_leads=1, n_classes=1)
        out = model(x, training=False).numpy()
        assert out.shape == (2, 1)
        assert np.all((out >= 0.0) & (out <= 1.0))
