def test_primary_response_identity(primary_run):
    metrics = primary_run["metrics"]["response"]
    assert abs(metrics["mean_daily_rank_ic"] - 0.08051064265247648) < 2e-12
    assert abs(metrics["rank_ic_ir"] - 2.4369723262735357) < 2e-10
    assert abs(primary_run["metrics"]["start_end_max_abs_difference"]) < 1e-12
