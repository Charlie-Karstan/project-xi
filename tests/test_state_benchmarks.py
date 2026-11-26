def test_matched_state_benchmarks(primary_run):
    table = primary_run["state_benchmarks"].set_index("Model")
    assert abs(table.loc["LINEAR", "MSE"] - 1.1650256051278767) < 2e-10
    assert abs(table.loc["ALTERNATIVE_XI", "MSE"] - 1.1221000221157185) < 2e-10
    assert abs(table.loc["PERSISTENCE", "MSE"] - 2.772044594596608) < 2e-10
