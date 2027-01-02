# Security Policy

## Scope
CardioSense AI is an educational/research ECG toolkit. It is **not** certified for clinical deployment or storing Protected Health Information (PHI).

## Built-In Hardening
- Strict CSV validation rejecting malformed rows, NUL bytes, non-finite numbers, UTF-16/32 encodings, and oversized uploads (`MAX_CONTENT_LENGTH`).
- Security headers on responses (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store` on analysis routes).
- Error responses sanitize stack traces and internal filesystem paths.
- Audit records retain only SHA-256 digests and scalar metadata — never raw waveform values.

## Reporting a Vulnerability
Please report suspected security issues privately via GitHub Security Advisories on `Ayushdevo/cardiosense-ai` rather than opening a public issue.
