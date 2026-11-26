#!/usr/bin/env python3
"""Reproduce the complete primary Project Xi chain."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from project_xi.pipeline import reproduce_primary


if __name__ == "__main__":
    result = reproduce_primary()
    print(json.dumps(result["metrics"], indent=2, default=float))
