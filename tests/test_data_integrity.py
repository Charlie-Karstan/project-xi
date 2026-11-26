import pytest

from project_xi.data import load_economic_inputs, load_state_model_inputs


@pytest.mark.research
def test_processed_inputs_have_expected_shapes():
    state = load_state_model_inputs()
    economic = load_economic_inputs()
    assert state["state"].shape == (3356, 2)
    assert len(economic["evaluation_dates"]) == 1396
    assert economic["returns"].shape[1] == 7
    assert economic["metadata"]["final_lockbox_accessed"] is False
