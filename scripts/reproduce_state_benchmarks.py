#!/usr/bin/env python3
"""Recompute Xi, LINEAR, Alternative Xi, and persistence on the matched evaluation sample."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from project_xi.data import load_economic_inputs
from project_xi.metrics import state_metrics
from project_xi.paths import REPRODUCED_OUTPUT_DIR
from project_xi.pipeline import refit_state_models
from project_xi.registry import STATE_BENCHMARKS


def main():
    result, endpoints = refit_state_models()
    dates = load_economic_inputs()["evaluation_dates"]
    table = pd.DataFrame([state_metrics(result["state"], endpoints[name], dates, name) for name in STATE_BENCHMARKS])
    destination = REPRODUCED_OUTPUT_DIR / "state_benchmarks.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
