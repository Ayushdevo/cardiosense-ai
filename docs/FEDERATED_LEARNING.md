# Federated Learning & Privacy Preservation

Cardiac datasets are siloed across hospitals with strict privacy requirements. `cardiosense.federated` provides clean reference primitives:

- **FedAvg & FedProx (`aggregation.py`)**: Sample-weighted aggregation and proximal drift regularization term.
- **Differential Privacy (`privacy.py`)**: L2 gradient clipping, isotropic Gaussian noise mechanism, and a conservative $(\epsilon, \delta)$ privacy-budget accountant.
- **Secure Aggregation (`secure_agg.py`)**: Pairwise zero-sum additive masking demo illustrating exact cancellation upon summation.
- **De-Identification (`deidentify.py`)**: Strips recognized PHI keys (`mrn`, `dob`, `ssn`, `patient_name`, etc.) and pseudonymizes subject identifiers with salted SHA-256 hashes.

Run: `python -m scripts.simulate_federated --rounds 5 --clients 4`
