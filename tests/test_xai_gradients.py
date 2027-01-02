import numpy as np
import pytest

from cardiosense.xai.gradients import (
    input_gradient_attribution,
    integrated_gradients_1d,
    smoothgrad_1d,
)


def test_gradient_attributions_on_tiny_keras_model():
    tf = pytest.importorskip("tensorflow")
    inputs = tf.keras.Input(shape=(16, 1))
    flat = tf.keras.layers.Flatten()(inputs)
    out = tf.keras.layers.Dense(1, activation="sigmoid", use_bias=False)(flat)
    model = tf.keras.Model(inputs, out)
    weights = np.zeros((16, 1), dtype=np.float32)
    weights[5, 0] = 3.0
    model.layers[-1].set_weights([weights])

    x = np.ones(16, dtype=np.float32)
    g = input_gradient_attribution(model, x)
    ig = integrated_gradients_1d(model, x, steps=16)
    sg = smoothgrad_1d(model, x, n_samples=4, noise_std=0.01)
    assert int(np.argmax(np.abs(g))) == 5
    assert int(np.argmax(np.abs(ig))) == 5
    assert sg.shape == (16,)
