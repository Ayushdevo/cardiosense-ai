import numpy as np
import pandas as pd
import pytest

from ecg_processing import prepare_signal


@pytest.mark.parametrize("sample", [float("nan"), float("inf"), -float("inf"), "text"])
def test_invalid_samples_are_rejected_without_compressing_timing(sample):
    values = list(range(20))
    values[5] = sample
    with pytest.raises(ValueError, match="numeric and finite"):
        prepare_signal(values, 10)


@pytest.mark.parametrize("constant", [0., 7., -2.])
def test_constant_signals_are_rejected(constant):
    with pytest.raises(ValueError, match="constant signal"):
        prepare_signal([constant] * 20, 10)


def test_large_finite_signal_is_normalized_without_overflow():
    values = np.array([-1e308, 1e308] * 10)
    with np.errstate(over="raise", invalid="raise"):
        segment, signal = prepare_signal(values, 10)
    assert segment.shape == (1, 10, 1)
    assert np.isfinite(signal).all()
    np.testing.assert_allclose(signal, [-1, 1] * 10)


def test_normalization_preserves_sample_order_and_length():
    values = np.arange(20, dtype=float)
    segment, signal = prepare_signal(values, 10)
    assert len(signal) == len(values)
    np.testing.assert_allclose(signal, (values - values.mean()) / values.std())
    np.testing.assert_allclose(segment[0, :, 0], (values[:10] - values[:10].mean()) / values[:10].std())


def test_cnn_window_is_independent_of_samples_after_the_window():
    first = np.sin(np.linspace(0, 4 * np.pi, 400))
    segment, _ = prepare_signal(first, 400)
    extended_segment, full_signal = prepare_signal(np.r_[first, np.ones(1000) * 30], 400)
    np.testing.assert_array_equal(extended_segment, segment)
    assert len(full_signal) == 1400


def test_constant_cnn_window_is_rejected_even_if_later_samples_vary():
    with pytest.raises(ValueError, match="constant signal"):
        prepare_signal([7.] * 400 + [1., 2.], 400)


def test_csv_with_missing_samples_is_rejected(tmp_path):
    import app
    path = tmp_path / "ecg.csv"
    values = np.sin(np.arange(500) / 10)
    values[10] = np.nan
    pd.DataFrame({"MLII": values}).to_csv(path, index=False)
    result, error = app.preprocess(path)
    assert result is None
    assert "missing values" in error


def test_unrepresentable_integer_samples_get_numeric_validation_error():
    with pytest.raises(ValueError, match="numeric and finite"):
        prepare_signal([1, 10**500], 2)


def test_complex_waveforms_are_not_silently_projected_to_real_samples():
    with pytest.raises(ValueError, match="numeric and finite"):
        prepare_signal(np.array([1+2j, 3+4j]), 2)


def test_normalization_is_centered_for_adjacent_small_finite_samples():
    lower = 1e-300
    upper = np.nextafter(lower, np.inf)
    signal = np.array([lower, upper] * 4)
    segment, normalized = prepare_signal(signal, len(signal))
    np.testing.assert_allclose(normalized, [-1., 1.] * 4)
    np.testing.assert_allclose(segment[0, :, 0], normalized)
    assert normalized.mean() == pytest.approx(0.0)
    assert normalized.std() == pytest.approx(1.0)
