"""Example showcasing 12-lead limb derivation, Einthoven check, axis, and eigen-leads."""

from __future__ import annotations

import numpy as np

from cardiosense.multilead import (
    check_einthoven_consistency,
    derive_limb_leads,
    estimate_electrical_axis,
)
from cardiosense.multilead.pca_lead import compute_eigen_leads


def main() -> None:
    t = np.linspace(0.0, 2.0, 360)
    lead_i = np.exp(-((t - 0.5) / 0.05) ** 2)
    lead_ii = 1.2 * np.exp(-((t - 0.5) / 0.05) ** 2)
    limb = derive_limb_leads(lead_i, lead_ii)
    print("Consistency:", check_einthoven_consistency(limb))
    print("QRS Axis:", estimate_electrical_axis(limb["I"], limb["aVF"]))
    mat = np.vstack(list(limb.values()))
    eig = compute_eigen_leads(mat, n_components=2)
    print("PCA explained variance:", eig["explained_variance_ratio"])


if __name__ == "__main__":
    main()
