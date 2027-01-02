"""Validate a multi-lead ECG CSV and run Einthoven/Goldberger consistency checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cardiosense.multilead import check_einthoven_consistency, read_multilead_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args(argv)
    leads = read_multilead_csv(args.csv_path)
    report = {
        "leads": list(leads.keys()),
        "samples_per_lead": len(next(iter(leads.values()))),
        "consistency": check_einthoven_consistency(leads),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
