"""Portable reproduction pipeline for the reference Project Xi model.

The primary route recomputes the filtered state from raw prices, refits the
frozen V28 Xi state engine, refits START_END, rebuilds the structural core,
and then applies the separated one-percent active-risk sleeve.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from project_xi_core.config import INVESTABLE_RETURN_PROXIES
from project_xi_core.data_loading import load_price_panel
from project_xi_core.features import build_features
from project_xi_core.garch import fit_spx_garch
from project_xi_core.imm import run_imm
from project_xi_core.phase import compute_phase
from project_xi_core.preprocessing import align_prices, compute_returns, configure_no_lookahead
from project_xi_core.portfolio_risk import V35Config, _kpis, _portfolio, _risk_data
from project_xi_core.structural_allocation import V35BConfig, _build_weights, _risk_prior
from project_xi_core.asset_response import V30Config, _fit_candidate
from project_xi_core.active_allocation import V35CConfig, _strategy
from project_xi_core.joint_allocation import V35IConfig, joint_allocator
from project_xi_core.expert_forecast import V28Config, _walk_model, causal_linear_endpoint

from .data import load_benchmark_endpoints, load_economic_inputs, load_state_model_inputs
from .figure_inputs import write_figure_inputs
from .inputs import require_research_inputs
from .metrics import response_metrics, state_metrics
from .paths import RAW_DATA_DIR, REPRODUCED_OUTPUT_DIR
from .registry import PRIMARY_MODEL, STATE_BENCHMARKS


def reconstruct_upstream_state(verbose=False):
    """Recompute the causal IMM and state-to-surface coordinates from raw CSVs."""
    price_panel, _ = load_price_panel(data_dir=RAW_DATA_DIR, verbose=verbose)
    price_panel = align_prices(
        price_panel,
        anchor="SPX",
        require_all_assets_start=True,
        verbose=verbose,
    )
    price_panel, returns = compute_returns(
        price_panel,
        anchor="SPX",
        return_proxy_map=INVESTABLE_RETURN_PROXIES,
        verbose=verbose,
    )
    strict, calibration_end = configure_no_lookahead(
        returns,
        strict_no_lookahead=True,
        calib_end=PRIMARY_MODEL["calibration_end"],
        verbose=verbose,
    )
    sigma_spx, garch_parameters = fit_spx_garch(
        returns,
        strict_no_lookahead=strict,
        calib_end=calibration_end,
    )
    features, standardized_features, feature_fit_statistics = build_features(
        returns,
        price_panel,
        sigma_spx,
        strict_no_lookahead=strict,
        calib_end=calibration_end,
    )
    imm = run_imm(
        standardized_features,
        strict_no_lookahead=strict,
        calib_end=calibration_end,
        latent_dim=PRIMARY_MODEL["latent_dim"],
        regime_count=PRIMARY_MODEL["regimes"],
        verbose=verbose,
    )
    _, phase, surface_state, adapter, adapter_diagnostics = compute_phase(
        imm["z_hat"],
        z_hat_fit=imm["z_hat"].loc[imm["idx_fit"]],
        latent_dim=imm["LATENT_DIM"],
        verbose=verbose,
        return_details=True,
    )
    latent = imm["z_hat"].join(imm["gamma_df"], how="left")
    return {
        "prices": price_panel,
        "returns": returns,
        "features": features,
        "standardized_features": standardized_features,
        "latent_state": latent,
        "phase_state": phase,
        "surface_state": surface_state[["s1", "s2"]],
        "adapter": adapter,
        "adapter_diagnostics": adapter_diagnostics,
        "garch_parameters": garch_parameters,
        "feature_fit_statistics": feature_fit_statistics,
        "calibration_end": calibration_end,
    }


def refit_state_models(state=None):
    """Refit the frozen V28 state architecture and return matched endpoints."""
    inputs = load_state_model_inputs()
    if state is not None:
        aligned = state.reindex(inputs["state"].index)
        if aligned.isna().to_numpy().any():
            raise ValueError("raw-data state does not cover the frozen V28 state sample")
        maximum_difference = float(np.max(np.abs(aligned.to_numpy() - inputs["state"].to_numpy())))
        if maximum_difference > 1e-10:
            raise RuntimeError(f"raw-to-state identity failed: max difference={maximum_difference:.3e}")
        inputs["state"] = aligned
    config = V28Config()
    endpoint, diagnostics, convergence = _walk_model(
        inputs["state"], inputs["phase_metrics"], inputs["research_dates"],
        PRIMARY_MODEL["name"], config, 2, config.gate_c, None, config.selected_em_budget,
    )
    result = {
        **inputs,
        "config": config,
        "selected_model": PRIMARY_MODEL["name"],
        "selected_endpoint": endpoint,
        "selected_gate_diagnostics": diagnostics,
        "convergence": convergence,
        "linear_endpoint": inputs["linear"].combine_first(causal_linear_endpoint(inputs["state"], config)),
        "model_selection_performed": False,
    }
    frozen_benchmarks = load_benchmark_endpoints()
    endpoints = {
        "XI": result["selected_endpoint"],
        "LINEAR": result["linear_endpoint"],
        "ALTERNATIVE_XI": frozen_benchmarks["ALTERNATIVE_XI"],
        "PERSISTENCE": result["state"].copy(),
    }
    return result, endpoints


def fit_start_end(state_result, economic_inputs):
    """Causally refit START_END from the frozen Xi state forecast."""
    score, _, confidence, diagnostics, realized_path, predicted_path = _fit_candidate(
        state_result["state"],
        economic_inputs["target"],
        state_result["selected_endpoint"],
        state_result["phase_metrics"],
        "START_END",
        V30Config(),
        False,
        None,
    )
    return score, confidence, diagnostics, realized_path, predicted_path


def rebuild_structural_core(economic_inputs):
    """Rebuild the balanced anchored no-signal core on its original history."""
    dates = economic_inputs["core_build_dates"]
    returns = economic_inputs["returns"]
    assets = economic_inputs["assets"]
    covariance, volatility, target_vol = _risk_data(returns, dates, economic_inputs["target_vol"], V35Config())
    prior = _risk_prior(volatility, assets, V35BConfig())
    row = pd.Series(
        {
            "family": "ANCHORED_ROBUST_MV",
            "lambda": np.nan,
            "half_life": 21.0,
            "scale": "causal",
            "kappa": 1.0,
            "max_share": 0.35,
        },
        name="ANCHORED_MV_K1_C0.35_CAUSAL",
    )
    zero_score = pd.DataFrame(0.0, index=dates, columns=assets)
    weights, shapes = _build_weights(
        zero_score,
        returns,
        dates,
        covariance,
        volatility,
        target_vol,
        prior,
        row,
        V35BConfig(),
        no_signal=True,
    )
    return weights, shapes, covariance, volatility, target_vol


def build_primary_portfolio(score, economic_inputs):
    """Apply the frozen separated Xi active sleeve to the reconstructed core."""
    evaluation_dates = economic_inputs["evaluation_dates"]
    core, core_shapes, covariance, volatility, target_vol = rebuild_structural_core(economic_inputs)
    evaluation_covariance = {date: covariance[date] for date in evaluation_dates}
    specification = pd.Series(
        {
            "active_risk": PRIMARY_MODEL["active_risk"],
            "smoothing_half_life": PRIMARY_MODEL["smoothing_half_life"],
            "active_sleeve": "COVARIANCE_AWARE",
        }
    )
    result = _strategy(
        score.reindex(evaluation_dates),
        core.reindex(evaluation_dates),
        economic_inputs["returns"].reindex(evaluation_dates),
        evaluation_dates,
        evaluation_covariance,
        volatility.reindex(evaluation_dates),
        target_vol.reindex(evaluation_dates),
        specification,
        V35CConfig(),
    )
    core_result = _portfolio(core.reindex(evaluation_dates), economic_inputs["returns"].reindex(evaluation_dates), 5.0)
    active = result["net"] - core_result["net"]
    folds = np.array_split(evaluation_dates, 4)
    active_ir = float(active.mean() / active.std(ddof=1) * math.sqrt(252))
    positive_folds = int(sum(active.loc[fold].mean() > 0 for fold in folds))
    metrics = {
        **_kpis(result, economic_inputs["returns"].reindex(evaluation_dates)["SPX"]),
        "active_return_annual": float(active.mean() * 252),
        "active_ir": active_ir,
        "positive_folds": positive_folds,
    }
    return result, core_result, metrics, core_shapes, covariance


def _write_primary_outputs(output, upstream, state_result, endpoints, score, response_diagnostics, portfolio, core_portfolio, metrics):
    output.mkdir(parents=True, exist_ok=True)
    upstream["latent_state"].rename_axis("date").to_csv(output / "latent_state.csv")
    upstream["phase_state"].rename_axis("date").to_csv(output / "phase_state.csv")
    np.savez_compressed(output / "metric_blocks.npz", phase_metrics=state_result["phase_metrics"])
    pd.concat({name: frame for name, frame in endpoints.items()}, axis=1).rename_axis("date").to_csv(output / "state_forecasts.csv")
    state_result["state"].shift(-PRIMARY_MODEL["horizon"]).rename_axis("date").to_csv(output / "realised_state_targets.csv")
    score.rename_axis("date").to_csv(output / "start_end_scores.csv")
    response_diagnostics.to_csv(output / "start_end_diagnostics.csv", index=False)
    portfolio["weights"].rename_axis("date").to_csv(output / "portfolio_weights.csv")
    portfolio["active_weights"].rename_axis("date").to_csv(output / "active_tilts.csv")
    pd.DataFrame(
        {
            "strategy_return_gross": portfolio["gross"],
            "strategy_return_net": portfolio["net"],
            "turnover": portfolio["turnover"],
            "trading_cost": portfolio["cost"],
            "core_return_net": core_portfolio["net"],
        }
    ).rename_axis("date").to_csv(output / "portfolio_returns.csv")
    portfolio["returns_xi_increment"].rename("active_return").rename_axis("date").to_csv(output / "active_returns.csv")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")


def reproduce_primary(output_dir=None, rebuild_upstream=True):
    """Run the complete primary chain and write inspectable outputs."""
    require_research_inputs()
    output = Path(output_dir) if output_dir is not None else REPRODUCED_OUTPUT_DIR / "primary"
    state_inputs = load_state_model_inputs()
    upstream = reconstruct_upstream_state(verbose=False) if rebuild_upstream else {
        "latent_state": pd.DataFrame(index=state_inputs["state"].index),
        "phase_state": state_inputs["state"],
        "surface_state": state_inputs["state"],
    }
    state_result, endpoints = refit_state_models(upstream["surface_state"] if rebuild_upstream else None)
    economic = load_economic_inputs()
    score, _, response_diagnostics, _, _ = fit_start_end(state_result, economic)
    response_reference = economic["start_end_reference"].reindex(score.index)
    response_identity = float(np.nanmax(np.abs(score.to_numpy() - response_reference.to_numpy())))
    if response_identity > 1e-12:
        raise RuntimeError(f"START_END identity failed: max difference={response_identity:.3e}")
    portfolio, core_portfolio, portfolio_metrics, _, _ = build_primary_portfolio(score, economic)
    evaluation_dates = economic["evaluation_dates"]
    state_table = pd.DataFrame([state_metrics(state_result["state"], endpoints[name], evaluation_dates, name) for name in STATE_BENCHMARKS])
    response = response_metrics(score, economic["target"], evaluation_dates)
    metrics = {
        "configuration": PRIMARY_MODEL,
        "state": state_table.set_index("Model").loc["XI"].to_dict(),
        "response": response,
        "portfolio": portfolio_metrics,
        "raw_to_state_max_abs_difference": float(np.max(np.abs(upstream["surface_state"].reindex(state_inputs["state"].index).to_numpy() - state_inputs["state"].to_numpy()))) if rebuild_upstream else None,
        "start_end_max_abs_difference": response_identity,
        "final_lockbox_accessed": False,
    }
    _write_primary_outputs(output, upstream, state_result, endpoints, score, response_diagnostics, portfolio, core_portfolio, metrics)
    write_figure_inputs(output, state_inputs["state"], state_inputs["phase_metrics"], state_result["config"], economic)
    state_table.to_csv(output / "state_benchmarks.csv", index=False)
    return {
        "upstream": upstream,
        "state_result": state_result,
        "endpoints": endpoints,
        "score": score,
        "portfolio": portfolio,
        "metrics": metrics,
        "state_benchmarks": state_table,
    }


def reproduce_joint_allocator_ablation(score, economic_inputs, tracking_risk):
    dates = economic_inputs["evaluation_dates"]
    result, zero, diagnostics, _ = joint_allocator(
        score.reindex(dates),
        economic_inputs["returns"].reindex(dates),
        dates,
        economic_inputs["target_vol"].reindex(dates),
        tracking_risk,
        V35IConfig(),
    )
    active = result["net"] - zero["net"]
    metrics = {
        **_kpis(result, economic_inputs["returns"].reindex(dates)["SPX"]),
        "active_return_annual": float(active.mean() * 252),
        "active_ir": float(active.mean() / active.std(ddof=1) * math.sqrt(252)),
    }
    return result, diagnostics, metrics


def configuration_snapshot():
    return {
        "primary_model": PRIMARY_MODEL,
        "v28": asdict(V28Config()),
        "v30": asdict(V30Config()),
        "v35b": asdict(V35BConfig()),
        "v35c": asdict(V35CConfig()),
    }
