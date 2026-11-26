import pytest

from project_xi.data import load_economic_inputs, load_state_model_inputs
from project_xi.audit import verify_development_bounds


@pytest.mark.research
def test_final_lockbox_not_accessed():
    assert load_economic_inputs()["metadata"]["final_lockbox_accessed"] is False
    verify_development_bounds(load_state_model_inputs(), load_economic_inputs())
