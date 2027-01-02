import numpy as np

from cardiosense.hrv.freq_domain import frequency_domain_hrv
from cardiosense.hrv.nonlinear import nonlinear_hrv, poincare_descriptors, sample_entropy


def test_frequency_and_nonlinear_hrv():
    t = np.arange(0, 60, 0.8)
    rr = 800.0 + 40.0 * np.sin(2 * np.pi * 0.25 * t) + 20.0 * np.sin(2 * np.pi * 0.1 * t)
    fd = frequency_domain_hrv(rr)
    assert fd["hf_power"] is not None and fd["hf_power"] > 0.0
    assert fd["lf_power"] is not None and fd["lf_power"] > 0.0
    assert fd["total_power"] > 0.0

    poinc = poincare_descriptors(rr)
    assert poinc["sd1_ms"] > 0.0
    assert poinc["sd2_ms"] > 0.0
    assert poinc["ellipse_area_ms2"] > 0.0
    samp = sample_entropy(rr)
    assert samp is not None and samp >= 0.0
    nl = nonlinear_hrv(rr)
    assert "sample_entropy" in nl


def test_short_rr_returns_none_gracefully():
    short = np.array([800.0, 810.0])
    assert frequency_domain_hrv(short)["total_power"] is None
    assert poincare_descriptors(short)["sd1_ms"] is None
    assert sample_entropy(short) is None
