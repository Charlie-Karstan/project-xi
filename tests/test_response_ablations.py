import pytest

from project_xi.data import load_economic_inputs
from project_xi.metrics import response_metrics


@pytest.mark.research
def test_incumbent_response_is_distinct_baseline():
    economic = load_economic_inputs()
    incumbent = response_metrics(economic["incumbent_response"], economic["target"], economic["evaluation_dates"])
    assert incumbent["mean_daily_rank_ic"] < 0.08051064265247648
