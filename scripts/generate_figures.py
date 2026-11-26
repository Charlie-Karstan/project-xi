#!/usr/bin/env python3
"""Generate research figures from cached outputs."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

from project_xi.paths import REPRODUCED_OUTPUT_DIR
from project_xi.plotting import generate_research_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=REPRODUCED_OUTPUT_DIR / "primary")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    try:
        names = generate_research_figures(args.primary, args.output)
    except (FileNotFoundError, ValueError, KeyError) as error:
        sys.exit(str(error))
    print(f"Rendered {len(names)} research figures in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
