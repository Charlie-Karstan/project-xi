import pickle

import pandas as pd
import pytest

from project_xi.inputs import checked_artifact_bytes
from project_xi.paths import REFERENCE_DATA_DIR


@pytest.mark.research
def test_frozen_v26_ablation_reference():
    table = pd.read_csv(REFERENCE_DATA_DIR / "state_ablations/component_ablation_full.csv").set_index("code")
    assert abs(table.loc["NO-RIEMANN", "state_mse"] - 2.410608855477843) < 1e-12
    assert abs(table.loc["MEMORY-INCUMBENT", "state_mse"] - 2.264717031668956) < 1e-12


@pytest.mark.research
def test_frozen_state_architecture_artifact_loads():
    archive = pickle.loads(checked_artifact_bytes("data/reference/state_architecture_ablation.pkl"))
    reference = pd.read_csv(REFERENCE_DATA_DIR / "state_ablations/component_ablation_full.csv").set_index("code")
    replay = archive["tables"]["component_ablation"].set_index("code")
    assert abs(float(replay.loc["NO-RIEMANN", "state_mse"]) - float(reference.loc["NO-RIEMANN", "state_mse"])) < 1e-12
