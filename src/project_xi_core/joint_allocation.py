"""Joint allocation benchmark used by the reproduction workflow."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from .portfolio_risk import V35Config
from .portfolio_risk import _portfolio
from .portfolio_risk import _risk_data
from .portfolio_risk import _scale_shape
from .portfolio_risk import _zscore
from .structural_allocation import V35BConfig
from .structural_allocation import _project_with_groups
from .structural_allocation import _risk_prior

@dataclass(frozen=True)
class V35IConfig:
    horizon: int = 42
    metric_neighbors: int = 24
    geodesic_segments: int = 2
    geodesic_maxiter: int = 2
    geodesic_tolerance: float = 1e-7
    validation_pairs: int = 12
    joint_tracking_risks: tuple[float, ...] = (.01, .02)
    smoothing_half_life: int = 21
    transaction_cost_bps: float = 5.0
    folds: int = 4
    seed: int = 3519


def _joint_shape(score, covariance, previous, prior, assets, config, signal_strength):
    base = V35BConfig(); mu = float(signal_strength) * base.expected_return_scale * .5 * _zscore(score)
    gamma, turnover_penalty, kappa = base.anchored_gamma, base.anchored_turnover_penalty, 1.0
    maximum_eigenvalue = max(np.linalg.eigvalsh(covariance).max(), 1e-8)
    step = .8 / max(2 * gamma * maximum_eigenvalue + 2 * turnover_penalty + 2 * kappa, base.expected_return_scale)
    weights = previous.copy()
    for _ in range(100):
        gradient = mu - 2 * gamma * covariance @ weights - 2 * turnover_penalty * (weights - previous) - 2 * kappa * (weights - prior)
        updated = _project_with_groups(weights + step * gradient, assets, base, .35)
        if np.max(np.abs(updated - weights)) < 1e-9: break
        weights = updated
    objective = {"signal": float(mu @ weights), "risk": float(gamma * weights @ covariance @ weights), "anchor": float(kappa * np.sum((weights-prior)**2)), "turnover": float(turnover_penalty * np.sum((weights-previous)**2))}
    return weights, objective


def _smooth(previous, desired, half_life):
    alpha = 1 - math.exp(math.log(.5) / max(float(half_life), 1)); return (1-alpha)*previous + alpha*desired


def joint_allocator(scores, returns, dates, target_vol, tracking_target, config):
    assets=list(scores.columns); v35=V35Config(); covariances, volatility, target=_risk_data(returns, dates, target_vol, v35); prior=_risk_prior(volatility, assets, V35BConfig())
    xi=pd.DataFrame(index=dates,columns=assets,dtype=float); zero=pd.DataFrame(index=dates,columns=assets,dtype=float); diagnostics=[]; previous_xi=prior.iloc[0].to_numpy(float); previous_zero=previous_xi.copy()
    for date in dates:
        covariance=covariances[date]; anchor=prior.loc[date].to_numpy(float); score=scores.loc[date].to_numpy(float)
        zero_shape,zero_obj=_joint_shape(score,covariance,previous_zero,anchor,assets,config,0)
        lower,upper=0.0,64.0; chosen=zero_shape; chosen_obj=zero_obj
        for _ in range(16):
            middle=.5*(lower+upper); candidate,obj=_joint_shape(score,covariance,previous_xi,anchor,assets,config,middle); risk=math.sqrt(max((candidate-zero_shape)@covariance@(candidate-zero_shape),0))
            if risk<tracking_target: lower=middle
            else: upper=middle
            chosen,chosen_obj=candidate,obj
        smooth_xi=_project_with_groups(_smooth(previous_xi,chosen,config.smoothing_half_life),assets,V35BConfig(),.35); smooth_zero=_project_with_groups(_smooth(previous_zero,zero_shape,config.smoothing_half_life),assets,V35BConfig(),.35)
        final_xi=_scale_shape(smooth_xi,covariance,float(target.loc[date]),v35); final_zero=_scale_shape(smooth_zero,covariance,float(target.loc[date]),v35)
        xi.loc[date]=final_xi;zero.loc[date]=final_zero;difference=final_xi-final_zero;actual_risk=math.sqrt(max(difference@covariance@difference,0))
        diagnostics.append({"date":date,"signal_strength":.5*(lower+upper),"tracking_risk":actual_risk,"signal_objective":chosen_obj["signal"],"risk_penalty":chosen_obj["risk"],"anchor_penalty":chosen_obj["anchor"],"turnover_penalty":chosen_obj["turnover"],"maximum_weight":final_xi.max(),"gross_exposure":np.abs(final_xi).sum()})
        previous_xi,previous_zero=smooth_xi,smooth_zero
    return _portfolio(xi,returns,config.transaction_cost_bps),_portfolio(zero,returns,config.transaction_cost_bps),pd.DataFrame(diagnostics),covariances
