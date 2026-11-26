#!/usr/bin/env python3
"""Compare separated and joint allocators using an identical START_END score."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from project_xi.data import load_economic_inputs
from project_xi.audit import frame_hash
from project_xi.paths import REPRODUCED_OUTPUT_DIR
from project_xi.pipeline import (
    build_primary_portfolio,
    fit_start_end,
    refit_state_models,
    reproduce_joint_allocator_ablation,
)


def main():
    state_result, _ = refit_state_models()
    economic = load_economic_inputs()
    score, *_ = fit_start_end(state_result, economic)
    score_hash = frame_hash(score)
    _, _, separated, _, _ = build_primary_portfolio(score, economic)
    assert frame_hash(score) == score_hash
    rows = [{"allocator": "EXISTING_ACTIVE_SLEEVE", **separated, "start_end_score_identical": True}]
    for risk, name in ((0.01, "JOINT_ANCHORED_AR1"), (0.02, "JOINT_ANCHORED_AR2")):
        _, _, metrics = reproduce_joint_allocator_ablation(score, economic, risk)
        assert frame_hash(score) == score_hash
        rows.append({"allocator": name, **metrics, "start_end_score_identical": frame_hash(score) == score_hash})
    table = pd.DataFrame(rows)
    table["start_end_score_sha256"] = score_hash
    destination = REPRODUCED_OUTPUT_DIR / "allocator_ablations.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
