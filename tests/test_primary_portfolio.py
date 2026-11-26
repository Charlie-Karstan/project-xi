def test_primary_portfolio_identity(primary_run):
    metrics = primary_run["metrics"]["portfolio"]
    assert abs(metrics["sharpe"] - 1.3006143159735462) < 2e-10
    assert abs(metrics["maximum_drawdown"] + 0.1386382399204572) < 2e-10
    assert abs(metrics["active_ir"] - 0.6125350853370272) < 2e-10
