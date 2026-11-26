"""Save plotting inputs alongside the primary reproduction."""

import math

import numpy as np
import pandas as pd

from project_xi_core.geometry import _metric_average
from project_xi_core.geometry import _phase_space
from project_xi_core.expert_forecast import _mature_rows


def write_figure_inputs(output, historical_state, phase_metrics, config, economic):
    """Export the original plot definitions' inputs without another model fit."""
    historical_state.join(economic["p_stress"].rename("p_stress")).join(
        economic["transition_size"].rename("transition_size")
    ).rename_axis("date").to_csv(output / "figure_state_context.csv")
    economic["target"].reindex(economic["evaluation_dates"]).rename_axis("date").to_csv(
        output / "figure_response_targets.csv"
    )

    phase = _phase_space(historical_state)
    positions = historical_state.index.get_indexer(economic["evaluation_dates"])
    if (positions < 0).any():
        raise ValueError("The evaluation dates must be present in the saved state.")
    blocks = np.array_split(positions, math.ceil(len(positions) / config.refit_step))
    rows = []
    dates = []
    for block in blocks:
        issue = int(block[0])
        history = _mature_rows(phase, historical_state, issue, config)
        if len(history) >= config.minimum_train:
            rows.append(np.diag(_metric_average(phase_metrics, history)))
            dates.append(historical_state.index[issue])
    pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="date"),
                 columns=["A11", "A22", "A33", "A44"]).to_csv(output / "figure_metric_coefficients.csv")
