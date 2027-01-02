# Privacy & De-Identification Guidance

- **Do not upload identifiable patient ECG recordings** to public demos or free-tier hosting.
- Use `scripts/generate_demo_csv.py` to generate synthetic recordings for smoke testing.
- Use `cardiosense.federated.deidentify.scrub_phi_metadata` to strip recognized PHI keys (`patient_name`, `mrn`, `dob`, `ssn`, `email`, etc.) and pseudonymize subject IDs with salted SHA-256 hashes.
- Audit logs produced by `cardiosense.clinical.audit` record input hashes, latency, and scalar summary metrics without storing raw ECG samples.
- HL7 FHIR R4 bundles exported via `/api/v2/fhir` default to `Patient/deidentified`.
