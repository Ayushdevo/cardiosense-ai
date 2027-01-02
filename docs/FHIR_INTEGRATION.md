# HL7 FHIR R4 Interoperability

`cardiosense.clinical.fhir.build_fhir_r4_bundle` emits a standards-aligned **HL7 FHIR R4 `Bundle` (`type: collection`)** containing:

- `Observation` resources with LOINC codes:
  - `8867-4` — Heart rate (`/min`)
  - `8633-0` — QRS duration (`ms`)
  - `8636-3` — Q-T interval corrected (`ms`)
  - `cardiosense-ai-label` — Experimental model classification string
- A `DiagnosticReport` (`11524-6`, EKG study) linking all observations with `status: preliminary` and an explicit non-diagnostic safety conclusion.

Call `POST /api/v2/fhir` or pass `include_fhir=true` to `POST /api/v2/analyze`.
