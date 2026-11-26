"""Phase-space coordinates, metric construction, and local chart geometry."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

_EPS = 1e-12


def _phase_space(state):
    velocity = state.diff()
    return pd.concat([state, velocity.rename(columns={"s1": "v1", "s2": "v2"})], axis=1)


def _safe_scale(values, axis=0):
    values = np.asarray(values, dtype=float)
    center = np.nanmedian(values, axis=axis)
    scale = 1.4826 * np.nanmedian(np.abs(values - center), axis=axis)
    fallback = np.nanstd(values, axis=axis)
    return np.maximum(np.where(scale > 1e-8, scale, fallback), 1e-6)


def _trajectory_tensor(state, horizons):
    return np.stack([(state.shift(-int(horizon)) - state).to_numpy(dtype=float) for horizon in horizons], axis=1)


def _regularize_metric(metric, maximum_condition):
    metric = 0.5 * (metric + metric.T)
    values, vectors = np.linalg.eigh(metric)
    values = np.maximum(values, 1e-4)
    floor = max(float(values.max()) / float(maximum_condition), 1e-4)
    values = np.maximum(values, floor)
    metric = vectors @ np.diag(values) @ vectors.T
    return metric / max(float(np.trace(metric) / len(metric)), _EPS)


def _learn_local_metric(standardized, trajectories, method, config):
    if method == "block":
        return np.eye(standardized.shape[1]), 0.0
    baseline_distance = np.linalg.norm(standardized, axis=1)
    count = min(int(config.preliminary_neighbors), len(standardized))
    selected = np.argpartition(baseline_distance, count - 1)[:count]
    x = standardized[selected]
    path = trajectories[selected][:, [1, 2, 3, 4]].copy()
    horizon_scale = _safe_scale(path.reshape(len(path), -1), axis=0)
    y = path.reshape(len(path), -1) / horizon_scale
    y -= np.nanmean(y, axis=0)
    x -= np.nanmean(x, axis=0)
    coefficient = np.linalg.solve(
        x.T @ x + float(config.metric_ridge) * np.eye(x.shape[1]),
        x.T @ y,
    )
    sensitivity = coefficient @ coefficient.T
    sensitivity /= max(float(np.trace(sensitivity) / len(sensitivity)), _EPS)
    blend = float(config.metric_blend)
    if method == "diagonal":
        learned = np.diag(np.diag(sensitivity))
    elif method == "lowrank":
        values, vectors = np.linalg.eigh(sensitivity)
        principal = vectors[:, -1:]
        learned = 0.5 * np.diag(np.diag(sensitivity)) + 0.5 * float(values[-1]) * (principal @ principal.T)
    else:
        raise ValueError(f"Unknown Riemannian metric {method}")
    metric = _regularize_metric((1.0 - blend) * np.eye(4) + blend * learned, config.metric_max_condition)
    fitted = x @ coefficient
    trajectory_r2 = 1.0 - np.nanmean((y - fitted) ** 2) / max(np.nanmean(y**2), _EPS)
    return metric, float(trajectory_r2)


HORIZONS=(7,21,42,63)


@dataclass(frozen=True)
class RiemannianCompositionalXiConfig:
    horizons:tuple[int,...]=HORIZONS
    all_flow_horizons:tuple[int,...]=(5,7,14,21,42,63)
    primary_horizon:int=42
    minimum_train:int=504
    maximum_train:int=900
    state_neighbors:int=110
    preliminary_neighbors:int=240
    metric_ridge:float=80.0
    metric_blend:float=.55
    metric_max_condition:float=50.0
    response_settings:tuple[tuple[str,int,float],...]=(("local",80,10.0),("baseline",100,20.0),("smooth",140,40.0))
    response_rank:int=1
    neighbors:int=100
    response_ridge:float=20.0
    tail_weight_strength:float=.75
    magnitude_epsilon:float=1e-6
    bootstrap_repetitions:int=500
    bootstrap_block_lengths:tuple[int,...]=(21,42,63)
    rolling_window:int=252
    softmax_beta:float=.25
    covariance_window:int=63
    maximum_gross:float=1.5
    transaction_cost_bps:float=5.0
    snapshot_step:int=126
    seed:int=4212

    @property
    def response_current_neighbors(self):return 100


def _phase_metric(train_z,query_z,trajectories,config):
    offsets=np.asarray(train_z)-np.asarray(query_z)
    state_scale=max(float(np.nanmedian(np.linalg.norm(offsets[:,:2],axis=1))),1e-6)
    velocity_scale=max(float(np.nanmedian(np.linalg.norm(offsets[:,2:],axis=1))),1e-6)
    scales=np.array([state_scale,state_scale,velocity_scale,velocity_scale])
    standardized=offsets/scales
    metric,fit_r2=_learn_local_metric(standardized,trajectories,"diagonal",config)
    inverse=np.diag(1.0/scales);raw=inverse@metric@inverse
    raw=.5*(raw+raw.T);eigen=np.linalg.eigvalsh(raw)
    return raw,standardized,metric,{"fit_r2":fit_r2,"minimum_eigenvalue":float(eigen[0]),"maximum_eigenvalue":float(eigen[-1]),"condition_number":float(eigen[-1]/max(eigen[0],1e-12)),"symmetry_error":float(np.max(np.abs(raw-raw.T))),"scales":scales}


def _response_pullback_metric(phase_metric):
    """Direct-sum pullback for x=(S_future, DeltaS, v_current).

    The selected phase metric is diagonal on Z=(S,v).  Future state and path
    displacement each embed through the state tangent block J_S=[I,0]^T;
    current velocity embeds through J_v=[0,I]^T.  The resulting product metric
    is diag(J_S' A J_S, J_S' A J_S, J_v' A J_v).  This preserves the active
    six-coordinate response architecture without applying a 4x4 tensor to 6D.
    """
    phase=np.asarray(phase_metric,float);state_block=phase[:2,:2];velocity_block=phase[2:,2:]
    output=np.zeros((6,6));output[:2,:2]=state_block;output[2:4,2:4]=state_block;output[4:,4:]=velocity_block
    output=.5*(output+output.T);values=np.linalg.eigvalsh(output)
    return output,{"minimum_eigenvalue":float(values[0]),"maximum_eigenvalue":float(values[-1]),"condition_number":float(values[-1]/max(values[0],1e-12)),"determinant":float(np.linalg.det(output)),"symmetry_error":float(np.max(np.abs(output-output.T))),"spd":bool(values[0]>0)}


def _metric_average(metrics,rows):
    values=np.asarray(metrics)[rows];valid=np.isfinite(values).all(axis=(1,2))
    if not valid.any():return np.eye(values.shape[-1])
    metric=np.mean(values[valid],axis=0);eigenvectors=np.linalg.eigh((metric+metric.T)/2)[1];eigenvalues=np.linalg.eigvalsh((metric+metric.T)/2)
    return eigenvectors@np.diag(np.maximum(eigenvalues,1e-6))@eigenvectors.T


def _matrix_power(metric,power):
    values,vectors=np.linalg.eigh((metric+metric.T)/2);return vectors@np.diag(np.maximum(values,1e-8)**power)@vectors.T


def _metric_power(metric, alpha):
    """Temper SPD anisotropy while retaining eigenvectors and determinant scale."""
    metric = 0.5 * (np.asarray(metric, float) + np.asarray(metric, float).T)
    values, vectors = np.linalg.eigh(metric)
    values = np.maximum(values, 1e-10)
    geometric_mean = float(np.exp(np.mean(np.log(values))))
    normalized = values / geometric_mean
    powered = geometric_mean * normalized ** float(alpha)
    result = (vectors * powered) @ vectors.T
    return 0.5 * (result + result.T)


def _legacy_metric(train_x, query_x):
    offsets = np.asarray(train_x, float) - np.asarray(query_x, float)
    scales = np.maximum(np.nanmedian(np.abs(offsets), axis=0), 1e-6)
    return np.diag(1.0 / scales**2)


def _metric_for_query(train_x, query_x, phase_metric, geometry, alpha=1.0):
    if geometry == "legacy":
        return _legacy_metric(train_x, query_x)
    metric, _ = _response_pullback_metric(phase_metric)
    return _metric_power(metric, alpha)
