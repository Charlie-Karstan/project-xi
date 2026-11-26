"""Read-only instrumentation of the frozen implementation during release checks."""

from contextlib import contextmanager
import hashlib
import inspect
from unittest.mock import patch

import numpy as np
import pandas as pd

from project_xi_core import asset_response as response_engine
from project_xi_core import expert_forecast as state_engine


def frame_hash(frame):
    """Hash values, dates, and column labels for matched-experiment assertions."""
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    digest.update(repr(list(frame.columns)).encode())
    return digest.hexdigest()


def validate_training_rows(rows, issue, horizon, index, stage):
    rows = np.asarray(rows, dtype=int)
    if not len(rows):
        return None
    if rows.min() < 0 or np.any(rows + horizon > issue):
        raise AssertionError(f"{stage}: unmatured training label at issue position {issue}")
    return {
        "stage": stage,
        "issue_date": index[issue],
        "training_start": index[rows.min()],
        "training_end": index[rows.max()],
        "latest_label_end": index[rows.max() + horizon],
        "training_rows": len(rows),
        "horizon": horizon,
        "label_maturity_margin_sessions": issue - rows.max() - horizon,
    }


@contextmanager
def audit_training_calls():
    """Observe actual state/response training rows without changing their values.

    The response observer reads the pinned caller's local row indices because
    its original array-only fitting interface does not expose dates. A changed
    caller fails this audit rather than silently declaring causality.
    """
    records = []
    mature_rows = state_engine._mature_rows
    local_response = response_engine._local_response

    def checked_mature_rows(phase, state, issue, config):
        rows = mature_rows(phase, state, issue, config)
        record = validate_training_rows(rows, issue, config.horizon, state.index, "Xi")
        if record is not None:
            records.append(record)
        return rows

    def checked_local_response(*args, **kwargs):
        caller = inspect.currentframe().f_back
        if caller.f_code is not response_engine._fit_candidate.__code__:
            raise AssertionError("Unexpected response caller; training-date audit needs review")
        context = caller.f_locals
        rows, issue, config = context["positions"], context["position"], context["config"]
        record = validate_training_rows(rows, issue, config.horizon, context["state"].index, "START_END")
        np.testing.assert_array_equal(args[4], context["target"].iloc[rows].to_numpy())
        records.append(record)
        del caller
        return local_response(*args, **kwargs)

    with patch.object(state_engine, "_mature_rows", checked_mature_rows), patch.object(
        response_engine, "_local_response", checked_local_response
    ):
        yield records


def verify_accounting(portfolio, returns, cost_bps):
    """Verify the frozen execution convention against independently computed series."""
    weights = portfolio["weights"]
    realized = returns.reindex(index=weights.index, columns=weights.columns)
    expected_gross = (weights.shift(1).fillna(0) * realized).sum(axis=1)
    np.testing.assert_allclose(portfolio["gross"], expected_gross, atol=1e-12, rtol=0)
    np.testing.assert_allclose(portfolio["net"], portfolio["gross"] - portfolio["cost"], atol=1e-12, rtol=0)
    turnover = weights.diff().abs().sum(axis=1).shift(1).fillna(0)
    np.testing.assert_allclose(portfolio["turnover"], turnover, atol=1e-12, rtol=0)
    np.testing.assert_allclose(portfolio["cost"], turnover * cost_bps / 10000, atol=1e-12, rtol=0)


def verify_development_bounds(state_inputs, economic):
    """Check the exact packaged development windows; no new lockbox is loaded."""
    state_index = state_inputs["state"].index
    evaluation_dates = economic["evaluation_dates"]
    if state_index.max() != pd.Timestamp("2020-11-04"):
        raise AssertionError("Frozen state input extends beyond its declared development buffer")
    if len(evaluation_dates) != 1396 or evaluation_dates.min() != pd.Timestamp("2015-01-22") or evaluation_dates.max() != pd.Timestamp("2020-08-06"):
        raise AssertionError("Research development evaluation window changed")
    if state_inputs["validation_dates"].max() >= state_inputs["research_dates"].min():
        raise AssertionError("Validation and research windows overlap")
    positions = state_index.get_indexer(evaluation_dates)
    if np.any(positions < 0) or np.any(positions + 42 >= len(state_index)):
        raise AssertionError("Research forecast labels do not fit in the development buffer")
    if economic["metadata"].get("final_lockbox_accessed") is not False:
        raise AssertionError("Frozen provenance does not exclude lockbox access")
