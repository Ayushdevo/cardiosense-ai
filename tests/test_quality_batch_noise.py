import numpy as np

from cardiosense.quality.batch_quality import select_best_window, sqi_timeline
from cardiosense.quality.noise_sim import (
    inject_emg_burst,
    inject_motion_step,
    inject_powerline_noise,
)


def test_sqi_timeline_and_noise_injectors():
    fs = 360.0
    t = np.arange(1440) / fs
    clean = 0.02 * np.sin(2 * np.pi * t)
    for c in np.arange(0.2, 3.8, 0.8):
        clean += np.exp(-((t - c) / 0.012) ** 2)
    noisy = inject_emg_burst(clean, start_ratio=0.5, end_ratio=1.0, std=0.8, seed=1)
    tl = sqi_timeline(noisy, fs, window_sec=2.0, step_sec=1.0)
    assert len(tl) >= 2
    best = select_best_window(noisy, fs, window_sec=2.0, step_sec=1.0)
    assert best["start_sample"] == 0
    assert inject_powerline_noise(clean, fs).shape == clean.shape
    assert inject_motion_step(clean, 100, step_amplitude=3.0)[-1] != clean[-1]
