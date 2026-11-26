from project_xi.registry import PRIMARY_MODEL
from project_xi_core.expert_forecast import V28Config
from project_xi.audit import validate_training_rows, verify_accounting
from project_xi.data import load_economic_inputs
import pandas as pd
import pytest


def test_maturity_and_purge_horizon_are_frozen():
    assert PRIMARY_MODEL["horizon"] == 42
    assert V28Config().horizon == 42


def test_observed_training_calls_use_matured_labels(primary_run):
    records = pd.DataFrame(primary_run["training_audit"])
    assert set(records.stage) == {"Xi", "START_END"}
    assert (records.latest_label_end <= records.issue_date).all()
    assert (records.label_maturity_margin_sessions >= 0).all()


def test_maturity_audit_rejects_future_label():
    with pytest.raises(AssertionError, match="unmatured"):
        validate_training_rows([5, 20], 61, 42, pd.bdate_range("2000-01-01", periods=100), "test")


def test_accounting_uses_lagged_weights_and_realized_turnover(primary_run):
    verify_accounting(primary_run["portfolio"], load_economic_inputs()["returns"], 5)


@pytest.mark.research
def test_future_state_mutation_does_not_change_frozen_block():
    import numpy as np
    from project_xi.data import load_state_model_inputs
    from project_xi_core.expert_forecast import _walk_model

    inputs = load_state_model_inputs()
    dates = inputs["research_dates"][:42]
    config = V28Config()
    original, _, _ = _walk_model(inputs["state"], inputs["phase_metrics"], dates, "Xi", config, 2, config.gate_c, None, 50)
    changed = inputs["state"].copy()
    changed.loc[changed.index > dates.max()] += 100
    mutated, _, _ = _walk_model(changed, inputs["phase_metrics"], dates, "Xi", config, 2, config.gate_c, None, 50)
    np.testing.assert_array_equal(original.loc[dates], mutated.loc[dates])


def test_unmatured_targets_do_not_change_response(primary_run):
    import numpy as np
    from project_xi_core.asset_response import _fit_candidate, V30Config

    result = primary_run["state_result"]
    endpoint = result["selected_endpoint"]
    issue_date = endpoint.dropna().index[0]
    issue = result["state"].index.get_loc(issue_date)
    stop = issue + 43
    state = result["state"].iloc[:stop].copy()
    query = endpoint.reindex(state.index).copy()
    query.loc[query.index != issue_date] = np.nan
    target = load_economic_inputs()["target"].reindex(state.index).copy()
    metric = result["phase_metrics"][:stop]
    original = _fit_candidate(state, target, query, metric, "START_END", V30Config())[0].loc[issue_date]
    target.iloc[issue - 41:] += 10
    state.iloc[issue + 1:] += 10
    mutated = _fit_candidate(state, target, query, metric, "START_END", V30Config())[0].loc[issue_date]
    assert original.notna().all()
    np.testing.assert_array_equal(original, mutated)
