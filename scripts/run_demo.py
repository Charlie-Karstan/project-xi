#!/usr/bin/env python3
"""Run an IMM and Xi state forecast on deterministic synthetic observations."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from project_xi.metrics import state_metrics
from project_xi.paths import OUTPUT_DIR
from project_xi.registry import PRIMARY_MODEL
from project_xi_core.imm import run_imm
from project_xi_core.phase import compute_phase
from project_xi_core.expert_forecast import V28Config, _walk_model


def demo():
    """Exercise the filter, projection and forecast on artificial data."""
    random = np.random.default_rng(42)
    index = pd.bdate_range("2000-01-03", periods=800)
    steps = np.arange(len(index))
    phase = steps / 25
    factors = np.column_stack([np.sin(phase), np.cos(phase), np.sin(phase / 3)])
    loadings = random.normal(size=(3, 5))
    noise_scale = np.where(steps % 190 < 35, 0.6, 0.15)
    observations = pd.DataFrame(
        factors @ loadings + noise_scale[:, None] * random.normal(size=(len(index), 5)),
        index=index,
    )
    imm = run_imm(
        observations, calib_end=index[399], latent_dim=PRIMARY_MODEL["latent_dim"],
        regime_count=PRIMARY_MODEL["regimes"], verbose=False,
    )
    _, _, adapted, _, _ = compute_phase(
        imm["z_hat"], z_hat_fit=imm["z_hat"].loc[imm["idx_fit"]],
        verbose=False, return_details=True,
    )
    state = adapted[["s1", "s2"]]
    config = V28Config()
    dates = state.index[-config.horizon - 84:-config.horizon]
    metrics = np.broadcast_to(np.eye(4), (len(state), 4, 4))
    endpoint, _, _ = _walk_model(
        state, metrics, dates, "XI", config, 2, config.gate_c, None, config.selected_em_budget,
    )
    return state.join(imm["gamma_df"]).join(endpoint.add_prefix("forecast_")).loc[dates], [
        state_metrics(state, prediction, dates, name, config.horizon)
        for name, prediction in (("XI", endpoint), ("PERSISTENCE", state))
    ]


if __name__ == "__main__":
    forecasts, summary = demo()
    destination = OUTPUT_DIR / "demo"
    destination.mkdir(parents=True, exist_ok=True)
    forecasts.rename_axis("synthetic_date").to_csv(destination / "synthetic_state_forecasts.csv")
    print("Synthetic observations and identity metric. No historical returns or portfolio evaluation.")
    print(pd.DataFrame(summary).to_string(index=False))
