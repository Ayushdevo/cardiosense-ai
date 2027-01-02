"""Multi-lead ECG parsing, Einthoven derivations, consistency checks, and plotting."""

from __future__ import annotations

from cardiosense.multilead.attention_pool import CrossLeadAttentionPool
from cardiosense.multilead.axis import estimate_electrical_axis
from cardiosense.multilead.consistency import check_einthoven_consistency
from cardiosense.multilead.correlation import lead_correlation_matrix
from cardiosense.multilead.leads import STANDARD_12_LEADS, derive_limb_leads, expand_to_6_limb_leads
from cardiosense.multilead.parser import read_multilead_csv
from cardiosense.multilead.pca_lead import compute_eigen_leads
from cardiosense.multilead.plot_grid import render_multilead_strip

__all__ = [
    "CrossLeadAttentionPool",
    "STANDARD_12_LEADS",
    "check_einthoven_consistency",
    "compute_eigen_leads",
    "derive_limb_leads",
    "estimate_electrical_axis",
    "expand_to_6_limb_leads",
    "lead_correlation_matrix",
    "read_multilead_csv",
    "render_multilead_strip",
]
