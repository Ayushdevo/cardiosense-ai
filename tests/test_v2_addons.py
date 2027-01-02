import numpy as np

from cardiosense.clinical.reference_ranges import check_reference_range
from cardiosense.edge.footprint import compression_footprint_table
from cardiosense.federated.sampling import select_clients_weighted
from cardiosense.foundation.schedules import cosine_warmup_lr
from cardiosense.hrv.autonomic import autonomic_balance_summary
from cardiosense.models.norms import rms_norm, swiglu
from cardiosense.monitoring.stats import metric_summary_stats
from cardiosense.multilead.correlation import lead_correlation_matrix
from cardiosense.quality.entropy import signal_energy_concentration, spectral_entropy
from cardiosense.signal.envelope import (
    analytic_envelope,
    instantaneous_frequency_hz,
    peak_to_rms_crest_factor,
    zero_crossing_rate,
)
from cardiosense.uncertainty.risk_control import select_recall_threshold
from cardiosense.xai.stability import attribution_stability


def test_signal_quality_hrv_addons():
    fs = 360.0
    t = np.arange(720) / fs
    sig = np.sin(2 * np.pi * 5.0 * t)
    assert zero_crossing_rate(sig) > 0.0
    assert analytic_envelope(sig).shape == sig.shape
    assert peak_to_rms_crest_factor(sig) > 1.0
    assert instantaneous_frequency_hz(sig, fs).size == sig.size - 1
    assert 0.0 <= spectral_entropy(sig, fs) <= 1.0
    assert 0.0 < signal_energy_concentration(sig) <= 1.0
    assert autonomic_balance_summary(rmssd_ms=50.0, sdnn_ms=60.0, lf_hf_ratio=1.2)["available"] is True


def test_xai_uncertainty_models_addons():
    x = np.linspace(0.0, 1.0, 20)
    stab = attribution_stability(lambda v: np.abs(v), x, noise_std=0.01, n_trials=3)
    assert stab["mean_spearman_stability"] > 0.9

    rc = select_recall_threshold([0.1, 0.2, 0.4, 0.7, 0.9], [0, 0, 1, 1, 1], min_recall=0.9)
    assert rc["achieved_recall"] >= 0.9

    mat = np.ones((4, 8))
    assert np.allclose(np.sqrt(np.mean(rms_norm(mat) ** 2, axis=-1)), 1.0)
    assert swiglu(mat, np.ones((8, 4)), np.ones((8, 4))).shape == (4, 4)
    assert cosine_warmup_lr(0, total_steps=10, warmup_steps=2, max_lr=1e-3) > 0.0


def test_multilead_edge_fed_clinical_mon_addons():
    t = np.linspace(0.0, 2.0, 100)
    corr = lead_correlation_matrix({"I": np.sin(t), "II": np.sin(t)})
    assert corr["matrix"][0][1] > 0.99
    fp = compression_footprint_table(1024, sparsity=0.5)
    assert fp["int8_pruned_kb"] < fp["int8_kb"] < fp["fp32_kb"]
    picked = select_clients_weighted(["A", "B", "C"], [10, 20, 30], 2, seed=0)
    assert len(picked) == 2
    assert check_reference_range("heart_rate_bpm", 72.0)["status"] == "within_typical_adult_range"
    stats = metric_summary_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["p50"] == 3.0
