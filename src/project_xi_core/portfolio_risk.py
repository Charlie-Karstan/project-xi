"""Shared covariance, exposure constraints, and portfolio accounting."""

from __future__ import annotations

from dataclasses import dataclass
from scipy.stats import kurtosis
from scipy.stats import skew
import numpy as np
import pandas as pd

EPS=1e-12


@dataclass(frozen=True)
class V35Config:
    horizon:int=42
    folds:int=4
    annualization:int=252
    covariance_lookback:int=126
    covariance_halflife:int=63
    covariance_shrinkage:float=.25
    target_vol_fallback:float=.12
    maximum_gross:float=1.5
    maximum_shape_weight:float=.45
    precious_metals_cap:float=.35
    transaction_cost_bps:float=5.0
    cost_sensitivity_bps:tuple[float,...]=(2.0,5.0,10.0)
    expected_return_scale:float=.05
    bootstrap_repetitions:int=500
    bootstrap_block:int=42
    seed:int=3535


def _zscore(values):
    values=np.asarray(values,float);standard=np.nanstd(values);result=np.zeros_like(values) if standard<EPS else np.clip((values-np.nanmean(values))/standard,-6,6);return np.nan_to_num(result)


def _project_shape(values,assets,config):
    values=np.maximum(np.nan_to_num(np.asarray(values,float)),0);values=np.ones(len(values)) if values.sum()<EPS else values
    weights=values/values.sum();group=np.array([asset in {"GOLD","SILVER"} for asset in assets])
    for _ in range(20):
        weights=np.clip(weights,0,config.maximum_shape_weight);weights/=max(weights.sum(),EPS)
        if weights[group].sum()>config.precious_metals_cap:
            excess=weights[group].sum()-config.precious_metals_cap;weights[group]*=config.precious_metals_cap/max(weights[group].sum(),EPS);room=np.maximum(config.maximum_shape_weight-weights[~group],0);weights[~group]+=excess*room/max(room.sum(),EPS)
        if weights.max()<=config.maximum_shape_weight+1e-10 and weights[group].sum()<=config.precious_metals_cap+1e-10:break
    return weights/max(weights.sum(),EPS)


def _covariance(history,config):
    clean=np.asarray(history,float);clean=np.nan_to_num(clean)
    if len(clean)<30:return np.eye(clean.shape[1])*.04
    age=np.arange(len(clean)-1,-1,-1);weight=np.exp(-np.log(2)*age/config.covariance_halflife);weight/=weight.sum();mean=weight@clean;centered=clean-mean;cov=np.einsum("n,ni,nj->ij",weight,centered,centered)*config.annualization;diagonal=np.diag(np.diag(cov));cov=(1-config.covariance_shrinkage)*cov+config.covariance_shrinkage*diagonal;return .5*(cov+cov.T)+np.eye(cov.shape[0])*1e-8


def _risk_data(returns,dates,target_vol,config):
    covariances={};volatility=pd.DataFrame(index=dates,columns=returns.columns,dtype=float)
    for date in dates:
        position=returns.index.get_loc(date);history=returns.iloc[max(0,position-config.covariance_lookback):position];cov=_covariance(history,config);covariances[date]=cov;volatility.loc[date]=np.sqrt(np.maximum(np.diag(cov),1e-8))
    target=target_vol.reindex(dates).ffill().fillna(config.target_vol_fallback).clip(.05,.25);return covariances,volatility,target


def _scale_shape(shape,covariance,target,config):
    risk=float(np.sqrt(max(shape@covariance@shape,EPS)));scale=min(float(target)/risk,config.maximum_gross);return shape*max(scale,0)


def _portfolio(weights,returns,cost_bps):
    weights=weights.reindex(returns.index).fillna(0);lagged=weights.shift(1).fillna(0);gross=(lagged*returns).sum(axis=1);turnover=weights.diff().abs().sum(axis=1).shift(1).fillna(0);cost=turnover*cost_bps/10000;net=gross-cost;return {"weights":weights,"gross":gross,"net":net,"turnover":turnover,"cost":cost,"asset_gross":lagged*returns}


def _kpis(result,spx):
    net=result["net"].dropna();gross=result["gross"].reindex(net.index);weights=result["weights"].reindex(net.index);turnover=result["turnover"].reindex(net.index);cost=result["cost"].reindex(net.index);equity=(1+net).cumprod();gross_equity=(1+gross).cumprod();years=len(net)/252;cagr=equity.iloc[-1]**(1/max(years,EPS))-1;vol=net.std(ddof=1)*np.sqrt(252);down=np.sqrt(np.mean(np.minimum(net,0)**2))*np.sqrt(252);monthly=(1+net).resample("ME").prod()-1;yearly=(1+net).resample("YE").prod()-1;benchmark=spx.reindex(net.index).fillna(0);variance=np.var(benchmark,ddof=1);beta=np.cov(net,benchmark,ddof=1)[0,1]/max(variance,EPS);alpha=(net.mean()-beta*benchmark.mean())*252;active=net-benchmark;normalized=weights.div(weights.sum(axis=1).replace(0,np.nan),axis=0).fillna(0);drawdown=equity/equity.cummax()-1
    return {"observations":len(net),"gross_total_return":gross_equity.iloc[-1]-1,"net_total_return":equity.iloc[-1]-1,"cagr":cagr,"annual_volatility":vol,"sharpe":net.mean()/max(net.std(ddof=1),EPS)*np.sqrt(252),"sortino":net.mean()*252/max(down,EPS),"downside_deviation":down,"maximum_drawdown":drawdown.min(),"calmar":cagr/max(abs(drawdown.min()),EPS),"var_95":net.quantile(.05),"expected_shortfall_95":net[net<=net.quantile(.05)].mean(),"skewness":skew(net,bias=False),"kurtosis":kurtosis(net,bias=False),"positive_month_fraction":(monthly>0).mean(),"positive_year_fraction":(yearly>0).mean(),"worst_month":monthly.min(),"worst_year":yearly.min(),"beta_to_spx":beta,"alpha_annual_to_spx":alpha,"correlation_to_spx":net.corr(benchmark),"information_ratio_vs_spx":active.mean()/max(active.std(ddof=1),EPS)*np.sqrt(252),"annual_turnover":turnover.mean()*252,"total_transaction_cost":cost.sum(),"average_active_positions":(weights>1e-6).sum(axis=1).mean(),"average_maximum_asset_weight":weights.max(axis=1).mean(),"herfindahl_concentration":(normalized**2).sum(axis=1).mean(),"gross_exposure_average":weights.abs().sum(axis=1).mean(),"gross_exposure_maximum":weights.abs().sum(axis=1).max(),"net_exposure_average":weights.sum(axis=1).mean()}
