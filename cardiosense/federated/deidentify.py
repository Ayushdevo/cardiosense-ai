"""De-identification scrubber stripping common PHI/PII keys from metadata dicts."""

from __future__ import annotations

import hashlib
from typing import Dict, Mapping

PHI_KEYS = {
    "name",
    "patient_name",
    "first_name",
    "last_name",
    "dob",
    "date_of_birth",
    "ssn",
    "mrn",
    "medical_record_number",
    "email",
    "phone",
    "address",
    "zip",
    "zipcode",
    "hospital_id",
}


def hash_subject_id(raw_id: str, *, salt: str = "cardiosense-v2") -> str:
    """Create a deterministic pseudonymous SHA-256 prefix for an identifier."""
    digest = hashlib.sha256(f"{salt}:{raw_id}".encode("utf-8")).hexdigest()
    return f"subj_{digest[:12]}"


def scrub_phi_metadata(metadata: Mapping[str, object]) -> Dict[str, object]:
    """Return copy of metadata with recognized PHI keys removed or pseudonymized."""
    cleaned: Dict[str, object] = {}
    for key, value in metadata.items():
        lower = key.strip().lower()
        if lower in PHI_KEYS:
            continue
        if lower in {"patient_id", "subject_id"} and isinstance(value, str):
            cleaned["pseudonym_id"] = hash_subject_id(value)
        else:
            cleaned[key] = value
    return cleaned
