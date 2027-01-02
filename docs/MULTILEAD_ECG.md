# Multi-Lead ECG Processing

`cardiosense.multilead` extends single-lead analysis to standard 12-lead workflows:

- **Lead Derivations (`leads.py`)**: Computes `III`, `aVR`, `aVL`, and `aVF` from `I` and `II` using Einthoven's and Goldberger's equations.
- **CSV Parser (`parser.py`)**: Reads rectangular multi-lead CSV files while skipping time/index columns.
- **Consistency Check (`consistency.py`)**: Measures NRMSE residuals for $I + III = II$ and $aVR + aVL + aVF = 0$ to catch lead swaps.
- **Electrical Axis (`axis.py`)**: Estimates frontal-plane QRS axis angle in degrees from `I` and `aVF`.
- **Eigen-Leads (`pca_lead.py`)**: SVD/PCA decomposition capturing dominant orthogonal variance components.
- **Cross-Lead Attention (`attention_pool.py`)**: Learnable-style attention weighting across leads.
- **Strip Renderer (`plot_grid.py`)**: Vertically stacked PNG waveform plots.
