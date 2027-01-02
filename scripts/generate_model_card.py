"""Emit MODEL_CARD.md or JSON metadata from the live model registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cardiosense.monitoring import build_model_card_data, render_model_card_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    data = build_model_card_data()
    content = json.dumps(data, indent=2) if args.format == "json" else render_model_card_markdown(data)
    if args.out is not None:
        args.out.write_text(content, encoding="utf-8")
    else:
        print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
