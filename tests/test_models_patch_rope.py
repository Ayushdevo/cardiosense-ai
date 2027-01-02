import numpy as np
import pytest

from cardiosense.models.patch_embed import PatchEmbedding1D, apply_rope_1d


def test_patch_embedding_and_rope_norm_preservation():
    x = np.linspace(-1.0, 1.0, 80)
    emb = PatchEmbedding1D(patch_size=16, in_channels=1, d_model=12)
    tokens = emb.forward(x)
    assert tokens.shape == (5, 12)
    rotated = apply_rope_1d(tokens)
    assert rotated.shape == tokens.shape
    # RoPE is an orthogonal rotation: row L2 norms are preserved.
    assert np.allclose(np.linalg.norm(rotated, axis=1), np.linalg.norm(tokens, axis=1))
    with pytest.raises(ValueError):
        apply_rope_1d(np.zeros((4, 5)))
