import numpy as np

from cardiosense.signal.rhythm_features import screen_rhythm_flags


def test_screen_rhythm_flags_detects_tachy_brady_irregular():
    assert "tachycardia_range_hr" in screen_rhythm_flags(np.full(10, 500.0))["flags"]
    assert "bradycardia_range_hr" in screen_rhythm_flags(np.full(10, 1150.0))["flags"]
    irreg = screen_rhythm_flags(np.array([600.0, 950.0, 520.0, 1100.0, 650.0, 1020.0]))
    assert "irregular_rr_spacing" in irreg["flags"]
