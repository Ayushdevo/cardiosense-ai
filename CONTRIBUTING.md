# Contributing to CardioSense AI

Thank you for contributing!

## Local Setup
```bash
git clone https://github.com/Ayushdevo/cardiosense-ai.git
cd cardiosense-ai
pip install -r requirements-dev.txt
python -m pytest -q
```

## Guidelines
1. Keep functions Python 3.9–3.12 compatible (`from __future__ import annotations`).
2. Avoid adding heavy runtime dependencies unless essential for production serving.
3. Preserve backwards compatibility for `/`, `/analyze`, `/api/analyze`, and `/api/health`.
4. Never remove medical-device safety disclaimers or claim clinical validation for reference/synthetic modules.
5. Add focused unit tests in `tests/` for every new feature or bug fix.
