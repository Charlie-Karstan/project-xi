"""Structural portfolio prior and constrained target weights."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from .portfolio_risk import EPS
from .portfolio_risk import V35Config
from .portfolio_risk import _project_shape
from .portfolio_risk import _scale_shape
from .portfolio_risk import _zscore

@dataclass(frozen=True)
class V35BConfig:
    annualization: int = 252
    horizon: int = 42
    folds: int = 4
    transaction_cost_bps: float = 5.0
    cost_sensitivity_bps: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0)
    fixed_vol_target: float = 0.10
    maximum_gross: float = 1.50
    precious_metals_cap: float = 0.35
    fixed_income_cap: float = 0.75
    expected_return_scale: float = 0.05
    anchored_gamma: float = 12.0
    anchored_turnover_penalty: float = 0.10
    bootstrap_repetitions: int = 500
    bootstrap_block: int = 42
    seed: int = 3536


def _config_v35(config: V35BConfig, max_share: float = 0.45) -> V35Config:
    return V35Config(
        horizon=config.horizon,
        folds=config.folds,
        annualization=config.annualization,
        maximum_gross=config.maximum_gross,
        maximum_shape_weight=max_share,
        precious_metals_cap=config.precious_metals_cap,
        transaction_cost_bps=config.transaction_cost_bps,
        expected_return_scale=config.expected_return_scale,
        bootstrap_repetitions=config.bootstrap_repetitions,
        bootstrap_block=config.bootstrap_block,
        seed=config.seed,
    )


def _risk_prior(volatility: pd.DataFrame, assets: list[str], config: V35BConfig) -> pd.DataFrame:
    projected = _config_v35(config)
    prior = pd.DataFrame(index=volatility.index, columns=assets, dtype=float)
    for date in volatility.index:
        prior.loc[date] = _project_shape(1.0 / np.maximum(volatility.loc[date].to_numpy(float), 1e-6), assets, projected)
    return prior


def _project_with_groups(values: np.ndarray, assets: list[str], config: V35BConfig, max_share: float) -> np.ndarray:
    projected = _project_shape(values, assets, _config_v35(config, max_share))
    fixed_income = np.array([asset in {"TLT", "HYG"} for asset in assets])
    if projected[fixed_income].sum() > config.fixed_income_cap:
        excess = projected[fixed_income].sum() - config.fixed_income_cap
        projected[fixed_income] *= config.fixed_income_cap / projected[fixed_income].sum()
        room = np.maximum(max_share - projected[~fixed_income], 0)
        projected[~fixed_income] += excess * room / max(room.sum(), EPS)
    return projected / max(projected.sum(), EPS)


def _smooth(previous: np.ndarray, desired: np.ndarray, half_life: float) -> np.ndarray:
    alpha = 1.0 - math.exp(math.log(0.5) / max(float(half_life), 1.0))
    return (1.0 - alpha) * previous + alpha * desired


def _anchored_shape(score, covariance, previous, prior, row, assets, config, no_signal=False):
    mu = np.zeros(len(assets)) if no_signal else config.expected_return_scale * 0.5 * _zscore(score)
    gamma = config.anchored_gamma
    turnover_penalty = config.anchored_turnover_penalty
    kappa = float(row.kappa)
    maximum_eigenvalue = max(np.linalg.eigvalsh(covariance).max(), 1e-8)
    step = 0.8 / max(2 * gamma * maximum_eigenvalue + 2 * turnover_penalty + 2 * kappa, config.expected_return_scale)
    weights = previous.copy()
    for _ in range(100):
        gradient = mu - 2 * gamma * covariance @ weights - 2 * turnover_penalty * (weights - previous) - 2 * kappa * (weights - prior)
        updated = _project_with_groups(weights + step * gradient, assets, config, float(row.max_share))
        if np.max(np.abs(updated - weights)) < 1e-9:
            break
        weights = updated
    return weights


def _build_weights(scores, returns, dates, covariances, volatility, target_vol, prior, row, config, no_signal=False, disable_smoothing=False, disable_scaling=False):
    assets = list(scores.columns)
    weights = pd.DataFrame(index=dates, columns=assets, dtype=float)
    shapes = pd.DataFrame(index=dates, columns=assets, dtype=float)
    previous = prior.iloc[0].to_numpy(float)
    for date in dates:
        score = np.zeros(len(assets)) if no_signal else scores.loc[date].to_numpy(float)
        risk_shape = prior.loc[date].to_numpy(float)
        if row.family == "LEGACY_PRIOR_XI":
            desired = _project_with_groups(risk_shape * np.exp(float(row["lambda"]) * _zscore(score)), assets, config, float(row.max_share))
        elif row.family == "ANCHORED_ROBUST_MV":
            desired = _anchored_shape(score, covariances[date], previous, risk_shape, row, assets, config, no_signal=no_signal)
        else:
            desired = risk_shape
        shape = desired if disable_smoothing else _smooth(previous, desired, float(row.half_life))
        shape = _project_with_groups(shape, assets, config, float(row.max_share))
        target = config.fixed_vol_target if row.scale == "fixed" else float(target_vol.loc[date])
        final = shape if disable_scaling else _scale_shape(shape, covariances[date], target, _config_v35(config, float(row.max_share)))
        shapes.loc[date] = shape
        weights.loc[date] = final
        previous = shape
    return weights, shapes
