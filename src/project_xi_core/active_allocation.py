"""Forecast-driven active sleeve and aligned execution accounting."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from .portfolio_risk import EPS
from .portfolio_risk import _portfolio

@dataclass(frozen=True)
class V35CConfig:
    horizon: int = 42
    annualization: int = 252
    transaction_cost_bps: float = 5.0
    active_cap: float = 0.15
    total_max_share: float = 0.45
    maximum_gross: float = 1.50
    active_gamma: float = 4.0
    active_turnover_penalty: float = 0.10
    bootstrap_repetitions: int = 500
    bootstrap_block: int = 42
    seed: int = 3537


def _smooth(previous, desired, half_life):
    alpha = 1 - math.exp(math.log(.5) / max(float(half_life), 1))
    return (1 - alpha) * previous + alpha * desired


def _zero_sum_clip(active, lower, cap):
    values = np.asarray(active, float).copy()
    for _ in range(20):
        values -= values.mean()
        values = np.minimum(np.maximum(values, lower), cap)
        if abs(values.sum()) < 1e-10:
            break
        free = (values > np.asarray(lower) + 1e-9) & (values < np.asarray(cap) - 1e-9)
        if free.any():
            values[free] -= values.sum() / free.sum()
    return values


def _active_direction(q, covariance, volatility, previous, sleeve, config):
    q = np.asarray(q, float)
    q = q - q.mean()
    if sleeve == "RANK_SIMPLE":
        direction = q / np.maximum(volatility, 1e-6)
    else:
        matrix = 2 * config.active_gamma * covariance + 2 * config.active_turnover_penalty * np.eye(len(q))
        rhs = q + 2 * config.active_turnover_penalty * previous
        direction = np.linalg.solve(matrix + np.eye(len(q)) * 1e-8, rhs)
    direction -= direction.mean()
    return direction


def _assert_aligned_portfolio_inputs(signal, core_weights, returns, dates, covariances, volatility, target_vol):
    expected_index = pd.DatetimeIndex(dates)
    expected_columns = returns.columns
    frames = {"signal": signal, "core_weights": core_weights, "returns": returns, "volatility": volatility}
    for name, frame in frames.items():
        if not frame.index.equals(expected_index):
            raise ValueError(f"{name} index is not exactly aligned to decision dates")
        if not frame.columns.equals(expected_columns):
            raise ValueError(f"{name} asset columns are not exactly aligned to returns")
        if frame.isna().to_numpy().any():
            raise ValueError(f"{name} contains NaNs; blanket NaN-to-zero conversion is forbidden")
    if not target_vol.index.equals(expected_index) or target_vol.isna().any():
        raise ValueError("target_vol is not fully aligned and finite")
    missing_covariance = [date for date in expected_index if date not in covariances]
    if missing_covariance:
        raise ValueError(f"missing covariance matrices for {len(missing_covariance)} dates")
    expected_shape = (len(expected_columns), len(expected_columns))
    for date in expected_index:
        covariance = np.asarray(covariances[date], float)
        if covariance.shape != expected_shape or not np.isfinite(covariance).all():
            raise ValueError(f"invalid covariance at {date}")


def _assert_invested_result(result, label="candidate"):
    weights = result["weights"]
    gross_exposure = weights.abs().sum(axis=1)
    nonzero_returns = int(result["gross"].abs().gt(EPS).sum())
    annual_volatility = float(result["net"].std(ddof=1) * np.sqrt(252))
    if gross_exposure.mean() <= .1:
        raise RuntimeError(f"{label} failed invested-portfolio check: mean gross exposure={gross_exposure.mean():.6g}")
    if annual_volatility <= EPS:
        raise RuntimeError(f"{label} failed non-zero volatility check")
    required_nonzero = min(100, max(1, len(result["gross"]) // 5))
    if nonzero_returns <= required_nonzero:
        raise RuntimeError(f"{label} failed non-zero return count: {nonzero_returns}")


def _strategy(signal, core_weights, returns, dates, covariances, volatility, target_vol, spec, config):
    assets = list(signal.columns)
    signal = signal.reindex(index=dates, columns=assets)
    core_weights = core_weights.reindex(index=dates, columns=assets)
    returns = returns.reindex(index=dates, columns=assets)
    volatility = volatility.reindex(index=dates, columns=assets)
    target_vol = target_vol.reindex(dates)
    _assert_aligned_portfolio_inputs(signal, core_weights, returns, dates, covariances, volatility, target_vol)
    total = pd.DataFrame(index=dates, columns=assets, dtype=float)
    active = pd.DataFrame(index=dates, columns=assets, dtype=float)
    ex_ante_tracking_error = pd.Series(index=dates, dtype=float)
    active_constraint_binding = pd.Series(False, index=dates, dtype=bool)
    previous = np.zeros(len(assets))
    for date in dates:
        core = core_weights.loc[date].to_numpy(float)
        covariance = covariances[date]
        direction = _active_direction(signal.loc[date], covariance, volatility.loc[date].to_numpy(float), previous, spec.active_sleeve, config)
        risk = float(np.sqrt(max(direction @ covariance @ direction, EPS)))
        desired = direction * (float(spec.active_risk) / risk) if risk > EPS else direction * 0
        gross = max(core.sum(), EPS)
        # The active sleeve may not add to an already over-cap core position, but
        # it must never be forced to offset a risk-only core when the signal is zero.
        upper = np.maximum(0.0, np.minimum(config.active_cap, config.total_max_share * gross - core))
        desired = _zero_sum_clip(desired, -np.minimum(core, config.active_cap), upper)
        smoothed = _smooth(previous, desired, spec.smoothing_half_life)
        realized_active = _zero_sum_clip(smoothed, -np.minimum(core, config.active_cap), upper)
        if not np.isfinite(realized_active).all():
            raise RuntimeError(f"active sleeve became non-finite at {date}")
        total.loc[date] = core + realized_active
        active.loc[date] = realized_active
        ex_ante_tracking_error.loc[date] = float(np.sqrt(max(realized_active @ covariance @ realized_active, 0)))
        active_constraint_binding.loc[date] = bool(np.any(np.isclose(realized_active, -np.minimum(core, config.active_cap), atol=1e-8)) or np.any(np.isclose(realized_active, upper, atol=1e-8)))
        previous = realized_active
    if not np.allclose(total.to_numpy(), core_weights.to_numpy() + active.to_numpy(), atol=1e-12, rtol=0):
        raise RuntimeError("core + active = combined-weight identity failed")
    result = _portfolio(total, returns, config.transaction_cost_bps)
    core_result = _portfolio(core_weights, returns, config.transaction_cost_bps)
    result["weights_core"] = core_weights
    result["active_weights"] = active
    result["weights_active"] = active
    result["weights_pre_scale"] = total.copy()
    result["scale_factor"] = pd.Series(1.0, index=dates, name="scale_factor")
    result["weights_final"] = result["weights"]
    result["returns_core_gross"] = core_result["gross"]
    result["returns_core_net"] = core_result["net"]
    result["returns_total_gross"] = result["gross"]
    result["returns_total_net"] = result["net"]
    result["returns_xi_increment_gross"] = result["gross"] - core_result["gross"]
    result["incremental_turnover_cost"] = result["cost"] - core_result["cost"]
    result["returns_xi_increment"] = result["net"] - core_result["net"]
    result["ex_ante_active_tracking_error"] = ex_ante_tracking_error
    result["active_constraint_binding"] = active_constraint_binding
    identity_error = (result["returns_total_net"] - result["returns_core_net"] - result["returns_xi_increment"]).abs().max()
    if identity_error > 1e-12:
        raise RuntimeError(f"net active-return identity failed: {identity_error}")
    _assert_invested_result(result)
    return result
