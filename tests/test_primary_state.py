def test_primary_state_identity(primary_run):
    metrics = primary_run["metrics"]["state"]
    assert metrics["n"] == 1396
    assert abs(metrics["MSE"] - 1.1203810946982375) < 2e-10
    assert abs(metrics["MAE"] - 0.7908159705258351) < 2e-10


def test_release_never_invokes_research_selection():
    import ast
    import inspect
    from project_xi.pipeline import refit_state_models

    tree = ast.parse(inspect.getsource(refit_state_models))
    assert not any(isinstance(node, ast.Name) and node.id == "run_v28" for node in ast.walk(tree))


def test_primary_endpoint_matches_frozen_reference(primary_run):
    import numpy as np
    import pandas as pd
    from project_xi.paths import REFERENCE_DATA_DIR

    reference = pd.read_csv(REFERENCE_DATA_DIR / "primary/state_forecasts.csv", index_col=0, parse_dates=True)
    endpoint = primary_run["state_result"]["selected_endpoint"]
    np.testing.assert_allclose(endpoint.reindex(reference.index), reference, atol=1e-12, rtol=0, equal_nan=True)
