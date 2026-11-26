import pandas as pd
import pytest

from project_xi.paths import REFERENCE_DATA_DIR


@pytest.mark.research
def test_allocator_reference_uses_identical_state_and_response():
    table = pd.read_csv(REFERENCE_DATA_DIR / "allocator_ablations/portfolio_metrics.csv")
    strong = table[table["state"].eq("XI")].set_index("allocator")
    assert abs(strong.loc["EXISTING_ACTIVE_SLEEVE", "sharpe"] - 1.3006143159735462) < 1e-12
    assert abs(strong.loc["JOINT_ANCHORED_AR1", "active_ir"] - 0.14821579042954516) < 1e-12
