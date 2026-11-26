#!/usr/bin/env python3
"""Verify the exact frozen historical V26 architecture-ablation experiment."""

from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from project_xi.paths import REFERENCE_DATA_DIR, REPRODUCED_OUTPUT_DIR
from project_xi.inputs import checked_artifact_bytes, require_research_inputs
from project_xi.registry import STATE_ABLATIONS


def main():
    require_research_inputs()
    source = pd.read_csv(REFERENCE_DATA_DIR / "state_ablations/component_ablation_full.csv")
    frozen = pickle.loads(checked_artifact_bytes("data/reference/state_architecture_ablation.pkl"))
    cached = frozen["tables"]["component_ablation"].set_index("code")
    sample_dates = pd.DatetimeIndex(frozen["tables"]["daily_loss_differential"]["date"])
    rows = []
    reference_code = STATE_ABLATIONS["METRIC_NORMALISED_K4"]
    reference_mse = float(source.set_index("code").loc[reference_code, "state_mse"])
    for experiment_id, code in STATE_ABLATIONS.items():
        row = source.set_index("code").loc[code]
        assert abs(float(cached.loc[code, "state_mse"]) - float(row.state_mse)) < 1e-12
        assert len(sample_dates) == int(row.observations)
        delta = float(row.state_mse - reference_mse)
        rows.append(
            {
                "experiment_id": experiment_id,
                "model": code,
                "sample_start": sample_dates.min().date().isoformat(),
                "sample_end": sample_dates.max().date().isoformat(),
                "n": int(row.observations),
                "MSE": float(row.state_mse),
                "loss_definition": "mean squared Euclidean endpoint error (sum over two coordinates)",
                "matched_reference": reference_code,
                "delta_MSE": delta,
                "relative_delta": delta / reference_mse,
                "reproducibility_level": "FROZEN HISTORICAL REPLAY",
            }
        )
    table = pd.DataFrame(rows)
    destination = REPRODUCED_OUTPUT_DIR / "state_ablations.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
