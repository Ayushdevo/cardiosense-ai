"""Modern Keras 1D ECG classifier builders (SE-ResNet1D, Transformer, Hybrid SSM-CNN)."""

from __future__ import annotations


def _require_tf():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required to build Keras architectures") from exc
    return tf


def _se_block(x, channels: int, reduction: int = 4):
    tf = _require_tf()
    s = tf.keras.layers.GlobalAveragePooling1D()(x)
    s = tf.keras.layers.Dense(max(4, channels // reduction), activation="relu")(s)
    s = tf.keras.layers.Dense(channels, activation="sigmoid")(s)
    s = tf.keras.layers.Reshape((1, channels))(s)
    return tf.keras.layers.Multiply()([x, s])


def build_se_resnet1d(
    input_length: int = 400,
    n_leads: int = 1,
    n_classes: int = 1,
    base_filters: int = 32,
):
    """Build a lightweight Squeeze-and-Excitation ResNet1D classifier."""
    tf = _require_tf()
    layers = tf.keras.layers
    inp = layers.Input(shape=(input_length, n_leads), name="ecg_input")
    x = layers.Conv1D(base_filters, 7, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    for filters, stride in [(base_filters, 1), (base_filters * 2, 2)]:
        shortcut = x
        x = layers.Conv1D(filters, 5, strides=stride, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv1D(filters, 5, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = _se_block(x, filters)
        if shortcut.shape[-1] != filters or stride != 1:
            shortcut = layers.Conv1D(filters, 1, strides=stride, padding="same", use_bias=False)(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)
        x = layers.Add()([x, shortcut])
        x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.25)(x)
    activation = "sigmoid" if n_classes == 1 else "softmax"
    out = layers.Dense(n_classes, activation=activation, name="prediction")(x)
    return tf.keras.Model(inp, out, name="cardiosense_se_resnet1d")


def build_ecg_transformer(
    input_length: int = 400,
    n_leads: int = 1,
    patch_size: int = 20,
    d_model: int = 32,
    n_heads: int = 4,
    n_classes: int = 1,
):
    """Build a compact Patch-Transformer 1D ECG classifier (Keras reference model)."""
    tf = _require_tf()
    layers = tf.keras.layers
    inp = layers.Input(shape=(input_length, n_leads), name="ecg_input")
    x = layers.Conv1D(d_model, kernel_size=patch_size, strides=patch_size, padding="valid", name="patch_proj")(inp)
    attn_out = layers.MultiHeadAttention(num_heads=n_heads, key_dim=max(4, d_model // n_heads))(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x, attn_out]))
    ffn = layers.Dense(d_model * 2, activation="gelu")(x)
    ffn = layers.Dense(d_model)(ffn)
    x = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x, ffn]))
    x = layers.GlobalAveragePooling1D()(x)
    activation = "sigmoid" if n_classes == 1 else "softmax"
    out = layers.Dense(n_classes, activation=activation, name="prediction")(x)
    return tf.keras.Model(inp, out, name="cardiosense_ecg_transformer")


def build_hybrid_conv_gru(
    input_length: int = 400,
    n_leads: int = 1,
    n_classes: int = 1,
):
    """Build a fast streaming-friendly Conv1D + Bidirectional GRU ECG architecture."""
    tf = _require_tf()
    layers = tf.keras.layers
    inp = layers.Input(shape=(input_length, n_leads), name="ecg_input")
    x = layers.Conv1D(24, 7, padding="same", activation="relu")(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(32, 5, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Bidirectional(layers.GRU(24))(x)
    x = layers.Dropout(0.2)(x)
    activation = "sigmoid" if n_classes == 1 else "softmax"
    out = layers.Dense(n_classes, activation=activation, name="prediction")(x)
    return tf.keras.Model(inp, out, name="cardiosense_conv_bigru")
