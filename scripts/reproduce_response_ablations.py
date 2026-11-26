#!/usr/bin/env python3
"""Compare the frozen incumbent response with recomputed START_END."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from project_xi.data import load_economic_inputs
from project_xi.audit import frame_hash
from project_xi.metrics import response_metrics
from project_xi.paths import REPRODUCED_OUTPUT_DIR
from project_xi.pipeline import build_primary_portfolio, fit_start_end, refit_state_models


def main():
    state_result, _ = refit_state_models()
    economic = load_economic_inputs()
    start_end, *_ = fit_start_end(state_result, economic)
    state_hash = frame_hash(state_result["selected_endpoint"])
    rows = []
    for name, score in (("EXISTING_RESPONSE", economic["incumbent_response"]), ("START_END", start_end)):
        portfolio, _, portfolio_metrics, _, _ = build_primary_portfolio(score, economic)
        metrics = response_metrics(score, economic["target"], economic["evaluation_dates"])
        assert frame_hash(state_result["selected_endpoint"]) == state_hash
        rows.append(
            {
                "response": name,
                **metrics,
                "active_return_annual": portfolio_metrics["active_return_annual"],
                "active_ir": portfolio_metrics["active_ir"],
                "sharpe": portfolio_metrics["sharpe"],
                "state_forecast_sha256": state_hash,
                "state_forecast_hash_equal": frame_hash(state_result["selected_endpoint"]) == state_hash,
                "reproducibility_level": "FROZEN INCUMBENT SCORE REPLAY" if name == "EXISTING_RESPONSE" else "RECOMPUTED START_END",
            }
        )
    table = pd.DataFrame(rows)
    destination = REPRODUCED_OUTPUT_DIR / "response_ablations.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
