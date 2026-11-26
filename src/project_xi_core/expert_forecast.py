"""Causal adaptive expert state forecasts and the linear endpoint benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Ridge
import math
import numpy as np
import pandas as pd
import warnings

from .geometry import _matrix_power
from .geometry import _metric_average
from .geometry import _phase_space

EPS = 1e-10


@dataclass(frozen=True)
class V28Config:
    horizon: int = 42
    minimum_train: int = 504
    maximum_train: int = 900
    refit_step: int = 42
    outer_folds: int = 4
    expert_ridge: float = 20.0
    gate_c: float = 0.01
    gate_tolerance: float = 1e-8
    gate_max_iter: int = 500
    em_budgets: tuple[int, ...] = (10, 20, 50)
    selected_em_budget: int = 50
    gate_temperatures: tuple[float, ...] = (0.35, 0.55, 0.75, 1.0)
    boundary_quantiles: tuple[float, float] = (0.01, 0.99)
    adaptive_deviation_ridges: tuple[float, ...] = (80.0, 200.0)
    numerical_tolerance: float = 1e-6
    bootstrap_repetitions: int = 500
    bootstrap_block_length: int = 42
    seed: int = 2828


def _robust_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.nanmedian(values, axis=0)
    scale = 1.4826 * np.nanmedian(np.abs(values - center), axis=0)
    fallback = np.nanstd(values, axis=0)
    scale = np.where(scale > 1e-8, scale, np.where(fallback > 1e-8, fallback, 1.0))
    return center, scale


def _mature_rows(phase: pd.DataFrame, state: pd.DataFrame, issue: int, config: V28Config) -> np.ndarray:
    last = issue - config.horizon
    first = max(0, last - config.maximum_train + 1)
    if last < first:
        return np.array([], dtype=int)
    rows = np.arange(first, last + 1)
    target = state.shift(-config.horizon) - state
    valid = phase.iloc[rows].notna().all(axis=1).to_numpy() & target.iloc[rows].notna().all(axis=1).to_numpy()
    return rows[valid]


def causal_linear_endpoint(state: pd.DataFrame, config: V28Config) -> pd.DataFrame:
    """Exact causal rolling ridge used by the established LINEAR benchmark."""
    representation = _phase_space(state)
    endpoint = pd.DataFrame(np.nan, index=state.index, columns=state.columns)
    identity = np.eye(representation.shape[1] + 1)
    identity[0, 0] = 0.0
    for position in range(config.minimum_train + config.horizon, len(state) - config.horizon):
        last = position - config.horizon
        first = max(0, last - config.maximum_train + 1)
        rows = np.arange(first, last + 1)
        x = representation.iloc[rows].to_numpy()
        y = (state.shift(-config.horizon) - state).iloc[rows].to_numpy()
        valid = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
        query = representation.iloc[position].to_numpy()
        if valid.sum() < config.minimum_train or not np.isfinite(query).all():
            continue
        center, scale = _robust_scale(x[valid])
        design = np.column_stack([np.ones(valid.sum()), (x[valid] - center) / scale])
        query_design = np.r_[1.0, (query - center) / scale]
        coefficient = np.linalg.solve(design.T @ design + 30.0 * identity, design.T @ y[valid])
        endpoint.iloc[position] = state.iloc[position].to_numpy() + query_design @ coefficient
    return endpoint


class _FixedClassGate:
    """Multinomial causal gate retaining all declared expert classes."""

    def __init__(self, experts: int, c: float, config: V28Config, seed: int):
        self.experts = experts
        self.c = c
        self.config = config
        self.seed = seed

    def fit(self, x: np.ndarray, labels: np.ndarray):
        self.mean = x.mean(0)
        self.scale = np.maximum(x.std(0), 1e-8)
        standardized = (x - self.mean) / self.scale
        missing = sorted(set(range(self.experts)) - set(np.unique(labels)))
        design = standardized
        target = labels.copy()
        weights = np.ones(len(labels))
        if missing:
            design = np.vstack([design, np.zeros((len(missing), design.shape[1]))])
            target = np.r_[target, missing]
            weights = np.r_[weights, np.full(len(missing), 1e-8)]
        model = LogisticRegression(
            C=self.c,
            solver="lbfgs",
            tol=self.config.gate_tolerance,
            max_iter=self.config.gate_max_iter,
            random_state=self.seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(design, target, sample_weight=weights)
        self.model = model
        self.solver_iterations = int(np.max(model.n_iter_))
        self.solver_converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        raw_coef = model.coef_ / self.scale[None, :]
        raw_intercept = model.intercept_ - raw_coef @ self.mean
        self.parameter_vector = np.r_[raw_intercept.ravel(), raw_coef.ravel()]
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probability = self.model.predict_proba((np.asarray(x) - self.mean) / self.scale)
        output = np.full((len(x), self.experts), EPS)
        output[:, self.model.classes_.astype(int)] = probability
        return output / output.sum(1, keepdims=True)


class _VerifiedXi:
    """One smooth nonlinear mixture with optional hierarchical expert deviations."""

    def __init__(self, metric, experts, gate_c, deviation_ridge, config, seed):
        self.metric = np.asarray(metric, float)
        self.expert_count = int(experts)
        self.gate_c = float(gate_c)
        self.deviation_ridge = deviation_ridge
        self.config = config
        self.seed = seed

    def _transform(self, x):
        return ((np.asarray(x) - self.center) / self.scale) @ self.root

    @staticmethod
    def _ridge_vector(model: Ridge) -> np.ndarray:
        return np.r_[np.asarray(model.intercept_).ravel(), np.asarray(model.coef_).ravel()]

    def _fit_experts(self, z, y, labels):
        if self.deviation_ridge is None:
            experts = []
            for expert in range(self.expert_count):
                membership = np.where(labels == expert, 1.0, 0.05)
                experts.append(Ridge(alpha=self.config.expert_ridge).fit(z, y, sample_weight=membership))
            return None, experts
        common = Ridge(alpha=self.config.expert_ridge).fit(z, y)
        residual = y - common.predict(z)
        deviations = []
        for expert in range(self.expert_count):
            membership = np.where(labels == expert, 1.0, 0.03)
            deviations.append(Ridge(alpha=self.deviation_ridge).fit(z, residual, sample_weight=membership))
        return common, deviations

    def _expert_forecasts(self, z, common, experts):
        values = np.stack([model.predict(z) for model in experts], axis=1)
        if common is not None:
            values += common.predict(z)[:, None, :]
        return values

    def fit(self, x, y, em_budget):
        self.center = np.mean(x, axis=0)
        self.scale = np.maximum(np.std(x, axis=0), 1e-8)
        scaled_metric = np.diag(self.scale) @ self.metric @ np.diag(self.scale)
        self.root = _matrix_power(scaled_metric, 0.5)
        z = self._transform(x)
        labels = KMeans(self.expert_count, n_init=8, random_state=self.seed).fit_predict(y)
        trajectory = []
        previous_parameters = previous_probability = previous_forecast = None
        fixed_point = numerical = False
        for iteration in range(1, em_budget + 1):
            gate = _FixedClassGate(self.expert_count, self.gate_c, self.config, self.seed + iteration).fit(z, labels)
            common, experts = self._fit_experts(z, y, labels)
            probability = np.clip(gate.predict_proba(z), EPS, 1.0)
            expert_forecasts = self._expert_forecasts(z, common, experts)
            mixed = np.einsum("nk,nkd->nd", probability, expert_forecasts)
            parts = [gate.parameter_vector]
            if common is not None:
                parts.append(self._ridge_vector(common))
            parts.extend(self._ridge_vector(model) for model in experts)
            parameters = np.concatenate(parts)
            parameter_delta = np.nan if previous_parameters is None else np.linalg.norm(parameters - previous_parameters) / max(np.linalg.norm(previous_parameters), EPS)
            probability_delta = np.nan if previous_probability is None else np.max(np.abs(probability - previous_probability))
            forecast_delta = np.nan if previous_forecast is None else np.max(np.linalg.norm(mixed - previous_forecast, axis=1))
            losses = np.sum((y[:, None, :] - expert_forecasts) ** 2, axis=2)
            new_labels = np.argmin(losses - 0.2 * np.log(probability), axis=1)
            fixed_point = np.array_equal(new_labels, labels)
            numerical = bool(
                iteration > 1
                and parameter_delta <= self.config.numerical_tolerance
                and probability_delta <= self.config.numerical_tolerance
                and forecast_delta <= self.config.numerical_tolerance
            )
            trajectory.append({
                "em_iteration": iteration,
                "parameter_displacement": parameter_delta,
                "gate_probability_displacement": probability_delta,
                "endpoint_forecast_displacement": forecast_delta,
                "label_change_fraction": float(np.mean(new_labels != labels)),
                "label_fixed_point": fixed_point,
                "numerical_convergence": numerical,
            })
            self.gate, self.common, self.experts = gate, common, experts
            previous_parameters, previous_probability, previous_forecast = parameters, probability, mixed
            labels = new_labels
            if fixed_point or numerical:
                break
        self.em_iterations = iteration
        self.label_fixed_point = fixed_point
        self.numerical_convergence = numerical
        self.hit_iteration_ceiling = iteration == em_budget and not (fixed_point or numerical)
        self.trajectory = pd.DataFrame(trajectory)
        self.lower, self.upper = np.quantile(z, self.config.boundary_quantiles, axis=0)
        self.temperature = self._select_temperature(z, y)
        return self

    def _probability(self, z, temperature=None):
        probability = np.clip(self.gate.predict_proba(z), EPS, 1.0)
        temperature = self.temperature if temperature is None else temperature
        probability = probability ** (1 / max(float(temperature), 1e-6))
        return probability / probability.sum(1, keepdims=True)

    def _select_temperature(self, z, y):
        experts = self._expert_forecasts(z, self.common, self.experts)
        scores = []
        for temperature in self.config.gate_temperatures:
            prediction = np.einsum("nk,nkd->nd", self._probability(z, temperature), experts)
            scores.append((np.mean(np.sum((y - prediction) ** 2, axis=1)), temperature))
        return float(min(scores)[1])

    def predict(self, x):
        z = np.clip(self._transform(x), self.lower, self.upper)
        probability = self._probability(z)
        experts = self._expert_forecasts(z, self.common, self.experts)
        return np.einsum("nk,nkd->nd", probability, experts), probability


def _walk_model(state, phase_metrics, dates, code, config, experts, gate_c, deviation_ridge, em_budget):
    phase = _phase_space(state)
    target = state.shift(-config.horizon) - state
    endpoint = pd.DataFrame(np.nan, index=state.index, columns=state.columns)
    diagnostics, convergence = [], []
    positions = state.index.get_indexer(pd.DatetimeIndex(dates))
    positions = positions[positions >= 0]
    blocks = np.array_split(positions, max(1, math.ceil(len(positions) / config.refit_step)))
    for block_number, block in enumerate(blocks, 1):
        rows = _mature_rows(phase, state, int(block.min()), config)
        valid = block[phase.iloc[block].notna().all(axis=1).to_numpy()]
        if len(rows) < config.minimum_train or not len(valid):
            continue
        metric = _metric_average(phase_metrics, rows)
        model = _VerifiedXi(metric, experts, gate_c, deviation_ridge, config, config.seed + block_number * 1009).fit(
            phase.iloc[rows].to_numpy(), target.iloc[rows].to_numpy(), em_budget
        )
        displacement, probability = model.predict(phase.iloc[valid].to_numpy())
        endpoint.iloc[valid] = state.iloc[valid].to_numpy() + displacement
        effective = np.exp(-np.sum(probability * np.log(np.maximum(probability, EPS)), axis=1))
        for offset, position in enumerate(valid):
            row = {
                "date": state.index[position], "model": code, "refit_block": block_number,
                "em_iterations": model.em_iterations, "label_fixed_point": model.label_fixed_point,
                "numerical_convergence": model.numerical_convergence, "hit_iteration_ceiling": model.hit_iteration_ceiling,
                "solver_converged": model.gate.solver_converged, "solver_iterations": model.gate.solver_iterations,
                "temperature": model.temperature, "effective_expert_count": effective[offset],
            }
            row.update({f"gate_probability_{number + 1}": probability[offset, number] for number in range(experts)})
            diagnostics.append(row)
        trace = model.trajectory.assign(model=code, refit_block=block_number, refit_date=state.index[int(block.min())], em_budget=em_budget)
        convergence.append(trace)
    return endpoint, pd.DataFrame(diagnostics), pd.concat(convergence, ignore_index=True) if convergence else pd.DataFrame()
