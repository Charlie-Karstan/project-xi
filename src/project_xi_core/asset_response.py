"""Locally weighted quadratic cross-asset response estimation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .geometry import _EPS
from .geometry import _metric_for_query

def _response_conditioning(state, endpoint):
    velocity = state.diff().fillna(0.0)
    displacement = endpoint - state
    return pd.concat(
        [
            endpoint.rename(columns={"s1": "future_s1", "s2": "future_s2"}),
            displacement.rename(columns={"s1": "path_ds1", "s2": "path_ds2"}),
            velocity.rename(columns={"s1": "velocity_s1", "s2": "velocity_s2"}),
        ],
        axis=1,
    )


def _deterministic_factors(target, maximum_rank):
    values = np.asarray(target, dtype=float)
    common = values.mean(axis=1)
    residual = values - common[:, None]
    asset_offset = residual.mean(axis=0)
    centered = residual - asset_offset
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    rank = min(int(maximum_rank), right.shape[0])
    loadings = right[:rank].T.copy()
    for factor in range(rank):
        anchor = int(np.argmax(np.abs(loadings[:, factor])))
        if loadings[anchor, factor] < 0.0:
            loadings[:, factor] *= -1.0
    scores = centered @ loadings
    factor_target = np.column_stack([common, scores])
    variance = singular**2
    explained = variance / max(float(variance.sum()), _EPS)
    return factor_target, asset_offset, loadings, singular, explained


EPS=1e-12


@dataclass(frozen=True)
class V30Config:
    horizon:int=42
    minimum_train:int=504
    maximum_train:int=900
    neighbors:int=100
    ridge:float=20.0
    hierarchical_ridge:float=40.0
    response_rank:int=1
    ranker_minimum_train:int=252
    fold_count:int=4
    bootstrap_repetitions:int=500
    bootstrap_block_length:int=42
    seed:int=3030


def _path_features(state,endpoint,phase_metrics,horizon,realised=False):
    columns=["start_s1","start_s2","end_s1","end_s2","ds1","ds2","mean_s1","mean_s2","riemannian_length","average_speed","maximum_speed","turning","inner_fraction","middle_fraction","outer_fraction"]
    result=pd.DataFrame(np.nan,index=state.index,columns=columns)
    for position in range(len(state)-horizon):
        start=state.iloc[position].to_numpy(float);end=endpoint.iloc[position].to_numpy(float)
        if not np.isfinite(end).all() or not np.isfinite(phase_metrics[position]).all():continue
        path=state.iloc[position:position+horizon+1].to_numpy(float) if realised else np.linspace(start,end,horizon+1)
        if len(path)!=horizon+1 or not np.isfinite(path).all():continue
        metric=np.asarray(phase_metrics[position],float)[:2,:2];metric=.5*(metric+metric.T);values,vectors=np.linalg.eigh(metric);metric=(vectors*np.maximum(values,1e-8))@vectors.T
        steps=np.diff(path,axis=0);lengths=np.sqrt(np.maximum(np.einsum("ni,ij,nj->n",steps,metric,steps),0));norm=np.linalg.norm(steps,axis=1)
        valid=(norm[:-1]>EPS)&(norm[1:]>EPS);turning=0.0 if not valid.any() else float(np.mean(np.arccos(np.clip(np.sum(steps[:-1][valid]*steps[1:][valid],axis=1)/(norm[:-1][valid]*norm[1:][valid]),-1,1))))
        radius=np.linalg.norm(path,axis=1);delta=end-start
        result.iloc[position]=[*start,*end,*delta,*path.mean(axis=0),lengths.sum(),lengths.mean(),lengths.max(),turning,(radius<1).mean(),((radius>=1)&(radius<2)).mean(),(radius>=2).mean()]
    return result


def _candidate_features(state,endpoint,path,kind):
    start=state.rename(columns={"s1":"start_s1","s2":"start_s2"});end=endpoint.rename(columns={"s1":"end_s1","s2":"end_s2"});delta=(endpoint-state).rename(columns={"s1":"ds1","s2":"ds2"});velocity=state.diff().fillna(0).rename(columns={"s1":"velocity_s1","s2":"velocity_s2"})
    if kind=="START_ONLY":return start
    if kind=="ENDPOINT_ONLY":return end
    if kind=="DISPLACEMENT_ONLY":return delta
    if kind=="START_END":return pd.concat([start,end,delta],axis=1)
    if kind=="START_DISPLACEMENT":return pd.concat([start,delta],axis=1)
    if kind=="PATH_RESPONSE":return path
    radial=np.sqrt((state**2).sum(axis=1)).replace(0,np.nan);unit=state.div(radial,axis=0).fillna(0);tangent=pd.DataFrame({"s1":-unit.s2,"s2":unit.s1},index=state.index)
    radial_component=(delta.to_numpy()*unit.to_numpy()).sum(axis=1);tangential_component=(delta.to_numpy()*tangent.to_numpy()).sum(axis=1);angle=np.arctan2(delta.ds2,delta.ds1);phase_change=np.arctan2(endpoint.s2,endpoint.s1)-np.arctan2(state.s2,state.s1)
    geometry=pd.DataFrame({"transition_magnitude":np.linalg.norm(delta.to_numpy(),axis=1),"direction_cos":np.cos(angle),"direction_sin":np.sin(angle),"radial_component":radial_component,"tangential_component":tangential_component,"phase_change":np.arctan2(np.sin(phase_change),np.cos(phase_change))},index=state.index)
    return pd.concat([start,end,delta,velocity,geometry],axis=1)


def _local_response(train_base,query_base,train_features,query_features,train_target,phase_metric,config,relative=False):
    metric=_metric_for_query(train_base,query_base,phase_metric,"riemannian",1.0);offset=train_base-query_base;distance=np.sqrt(np.maximum(np.einsum("ni,ij,nj->n",offset,metric,offset),0));count=min(config.neighbors,len(distance));selected=np.argpartition(distance,count-1)[:count];radius=max(float(distance[selected].max()),1e-8);weights=np.exp(-.5*(distance[selected]/radius)**2)
    x=train_features[selected];q=query_features;scale=np.nanmedian(np.abs(x-q),axis=0);scale=np.maximum(scale,1e-6);z=(x-q)/scale;design=np.column_stack([np.ones(len(z)),z,z*z]);penalty=np.eye(design.shape[1])*(config.hierarchical_ridge if relative else config.ridge);penalty[0,0]=0
    local_target=train_target[selected]
    target=local_target-local_target.mean(axis=1,keepdims=True) if relative else local_target
    factors,asset_offset,loadings,_,_=_deterministic_factors(target,config.response_rank);root=np.sqrt(weights);coef=np.linalg.solve((design*root[:,None]).T@(design*root[:,None])+penalty,(design*root[:,None]).T@(factors*root[:,None]));factor_level=coef[0];score=asset_offset+factor_level[0]+loadings[:,:config.response_rank]@factor_level[1:config.response_rank+1]
    fitted=design@coef;factor_var=np.average((factors-fitted)**2,axis=0,weights=weights);asset_var=np.repeat(factor_var[0],len(asset_offset))+np.sum(loadings[:,:config.response_rank]**2*factor_var[1:config.response_rank+1],axis=1);confidence=1/(1+asset_var/max(np.nanmedian(asset_var),EPS))
    return score,confidence,{"effective_n":weights.sum()**2/max(np.sum(weights**2),EPS),"support_radius":radius,"local_variance":float(np.mean(asset_var)),"metric_condition_number":float(np.linalg.cond(metric))}


def _fit_candidate(state,target,predicted_endpoint,phase_metrics,kind,config,relative=False,progress=None):
    actual_endpoint=state.shift(-config.horizon);realised_path=_path_features(state,actual_endpoint,phase_metrics,config.horizon,True);predicted_path=_path_features(state,predicted_endpoint,phase_metrics,config.horizon,False)
    train_base=_response_conditioning(state,actual_endpoint);production_base=_response_conditioning(state,predicted_endpoint);clairvoyant_base=train_base
    train_features=_candidate_features(state,actual_endpoint,realised_path,kind);production_features=_candidate_features(state,predicted_endpoint,predicted_path,kind);clairvoyant_features=train_features
    production=pd.DataFrame(np.nan,index=state.index,columns=target.columns);clairvoyant=production.copy();confidence=production.copy();diagnostics=[]
    start=config.minimum_train+config.horizon
    for iteration,position in enumerate(range(start,len(state)-config.horizon),1):
        if not np.isfinite(phase_metrics[position]).all():continue
        last=position-config.horizon;first=max(0,last-config.maximum_train+1);positions=np.arange(first,last+1)
        valid=train_base.iloc[positions].notna().all(axis=1).to_numpy()&train_features.iloc[positions].notna().all(axis=1).to_numpy()&target.iloc[positions].notna().all(axis=1).to_numpy();positions=positions[valid]
        if len(positions)<config.minimum_train or production_base.iloc[position].isna().any() or production_features.iloc[position].isna().any():continue
        common=(train_base.iloc[positions].to_numpy(),train_features.iloc[positions].to_numpy(),target.iloc[positions].to_numpy(),phase_metrics[position],config,relative)
        prod,conf,diag=_local_response(common[0],production_base.iloc[position].to_numpy(),common[1],production_features.iloc[position].to_numpy(),*common[2:]);oracle,_,_=_local_response(common[0],clairvoyant_base.iloc[position].to_numpy(),common[1],clairvoyant_features.iloc[position].to_numpy(),*common[2:])
        production.iloc[position]=prod;clairvoyant.iloc[position]=oracle;confidence.iloc[position]=conf;diagnostics.append({"date":state.index[position],"candidate":kind,"relative_target":relative,**diag})
        if progress and iteration%500==0:progress(None,f"{kind}: {iteration}")
    return production,clairvoyant,confidence,pd.DataFrame(diagnostics),realised_path,predicted_path
