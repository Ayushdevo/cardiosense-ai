import numpy as np

from cardiosense.signal.wavelet_features import cwt_ricker_energy, ricker_wavelet


def test_cwt_ricker_energy_peaks_at_impulse():
    fs = 360.0
    sig = np.zeros(360)
    sig[180] = 1.0
    wav = ricker_wavelet(21, 3.0)
    assert wav.shape == (21,)
    energies = cwt_ricker_energy(sig, fs, scales_ms=(15.0, 25.0))
    assert int(np.argmax(energies["scale_15ms"])) == 180
