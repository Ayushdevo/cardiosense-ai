import numpy as np
import pytest

from cardiosense.signal.validation import (
    ensure_1d_signal,
    ensure_2d_multilead,
    ensure_sampling_rate,
)


def test_ensure_sampling_rate_valid():
    assert ensure_sampling_rate(360) == 360.0
    assert ensure_sampling_rate(250.5) == 250.5


@pytest.mark.parametrize("bad", [0, -100, float("nan"), float("inf"), True, "360"])
def test_ensure_sampling_rate_invalid(bad):
    with pytest.raises(ValueError):
        ensure_sampling_rate(bad)


def test_ensure_1d_signal_accepts_list_and_array():
    out = ensure_1d_signal([1, 2, 3, 4], min_length=4, allow_constant=False)
    assert out.dtype == np.float64
    assert out.shape == (4,)


def test_ensure_1d_signal_rejects_bad_inputs():
    with pytest.raises(ValueError):
        ensure_1d_signal([1.0, 1.0, 1.0], allow_constant=False)
    with pytest.raises(ValueError):
        ensure_1d_signal([1.0, float("nan"), 2.0])
    with pytest.raises(ValueError):
        ensure_1d_signal([True, False, True])
    with pytest.raises(ValueError):
        ensure_1d_signal(np.zeros((2, 4)))
    with pytest.raises(ValueError):
        ensure_1d_signal(np.ma.array([1.0, 2.0], mask=[True, False]))
    with pytest.raises(ValueError):
        ensure_1d_signal([1 + 2j, 3 + 4j])


def test_ensure_2d_multilead_valid_and_invalid():
    arr = ensure_2d_multilead([[1, 2, 3], [4, 5, 6]], min_samples=3)
    assert arr.shape == (2, 3)
    with pytest.raises(ValueError):
        ensure_2d_multilead([1, 2, 3])
    with pytest.raises(ValueError):
        ensure_2d_multilead([[1, 2]], min_samples=4)
