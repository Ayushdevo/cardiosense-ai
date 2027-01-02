"""Multi-lead ECG parsing, Einthoven derivations, consistency checks, and plotting."""

from __future__ import annotations

from cardiosense.multilead.attention_pool import CrossLeadAttentionPool
from cardiosense.multilead.consistency import check_einthoven_consistency
from cardiosense.multilead.leads import STANDARD_12_LEADS, derive_limb_leads, expand_to_6_limb_leads
from cardiosense.multilead.parser import read_multilead_csv
from cardiosense.multilead.plot_grid import render_multilead_strip

__all__ = [
    "CrossLeadAttentionPool",
    "STANDARD_12_LEADS",
    "check_einthoven_consistency",
    "derive_limb_leads",
    "expand_to_6_limb_leads",
    "read_multilead_csv",
    "render_multilead_strip",
]
