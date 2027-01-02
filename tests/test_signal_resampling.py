import numpy as np
import pytest

from cardiosense.signal.resampling import (
    align_center_crop_or_pad,
    resample_ecg,
    segment_signal,
)


def test_resample_ecg_length_and_identity():
    sig = np.sin(np.linspace(0, 8 * np.pi, 360))
    same = resample_ecg(sig, 360.0, 360.0)
    assert np.allclose(same, sig)
    down = resample_ecg(sig, 360.0, 180.0)
    assert abs(len(down) - 180) <= 1


def test_segment_signal_drop_last_and_pad():
    sig = np.arange(10, dtype=float)
    wins = segment_signal(sig, window_size=4, step_size=3, drop_last=True)
    assert wins.shape == (3, 4)
    padded = segment_signal(sig, window_size=4, step_size=4, drop_last=False)
    assert padded.shape == (3, 4)
    assert padded[-1, 2] == 0.0
    assert segment_signal(sig[:2], window_size=4, drop_last=True).shape == (0, 4)


def test_align_center_crop_or_pad():
    sig = np.arange(10, dtype=float)
    cropped, pad = align_center_crop_or_pad(sig, 6)
    assert pad == 0 and np.array_equal(cropped, np.array([2, 3, 4, 5, 6, 7]))
    padded, pad_count = align_center_crop_or_pad(np.ones(4), 10)
    assert pad_count == 6 and padded.shape == (10,) and np.sum(padded) == 4.0
    with pytest.raises(ValueError):
        align_center_crop_or_pad(sig, 0)
