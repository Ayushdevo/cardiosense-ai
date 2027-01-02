import numpy as np

from cardiosense.foundation.clip import clip_infonce_loss, cosine_similarity_matrix
from cardiosense.foundation.mae import apply_mae_mask_1d, create_patch_mask, mae_reconstruction_loss


def test_mae_masking_and_reconstruction_loss():
    x = np.arange(100, dtype=float)
    mask = create_patch_mask(10, mask_ratio=0.5, seed=3)
    assert int(np.sum(mask)) == 5
    masked_x, m2 = apply_mae_mask_1d(x, patch_size=10, mask_ratio=0.4, seed=3)
    assert masked_x.shape == (100,)
    assert mae_reconstruction_loss(x, x, m2, 10) == 0.0
    assert mae_reconstruction_loss(x, masked_x, m2, 10) > 0.0


def test_clip_infonce_prefers_aligned_pairs():
    aligned = np.eye(4)
    loss_good = clip_infonce_loss(aligned, aligned, temperature=0.1)
    loss_bad = clip_infonce_loss(aligned, aligned[::-1], temperature=0.1)
    assert loss_good < loss_bad
    sim = cosine_similarity_matrix(aligned, aligned)
    assert np.allclose(np.diag(sim), 1.0)
