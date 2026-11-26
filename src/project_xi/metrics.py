"""Matched state, response, and portfolio metrics for the reference evaluation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def state_metrics(state, endpoint, dates, name, horizon=42):
    actual = state.shift(-horizon).reindex(dates)
    prediction = endpoint.reindex(dates)
    valid = actual.notna().all(axis=1) & prediction.notna().all(axis=1)
    actual, prediction = actual.loc[valid], prediction.loc[valid]
    error = actual - prediction
    return {
        "Model": name,
        "MSE": float(np.mean(error.to_numpy() ** 2)),
        "MAE": float(np.mean(np.abs(error.to_numpy()))),
        "Pearson": float(pearsonr(actual.to_numpy().ravel(), prediction.to_numpy().ravel()).statistic),
        "Spearman": float(spearmanr(actual.to_numpy().ravel(), prediction.to_numpy().ravel()).statistic),
        "n": int(len(error)),
    }


def response_metrics(scores, target, dates):
    score, realized = scores.reindex(dates), target.reindex(dates)
    valid = score.notna().all(axis=1) & realized.notna().all(axis=1)
    score, realized = score.loc[valid], realized.loc[valid]
    rank_ic = pd.Series(
        [score.loc[date].corr(realized.loc[date], method="spearman") for date in score.index],
        index=score.index,
    )
    spread = pd.Series(
        [realized.loc[date, score.loc[date].idxmax()] - realized.loc[date, score.loc[date].idxmin()] for date in score.index],
        index=score.index,
    )
    return {
        "observations": int(len(score)),
        "panel_mse": float(np.mean((score.to_numpy() - realized.to_numpy()) ** 2)),
        "panel_mae": float(np.mean(np.abs(score.to_numpy() - realized.to_numpy()))),
        "panel_pearson": float(pearsonr(score.to_numpy().ravel(), realized.to_numpy().ravel()).statistic),
        "mean_daily_rank_ic": float(rank_ic.mean()),
        "rank_ic_ir": float(rank_ic.mean() / rank_ic.std(ddof=1) * math.sqrt(252)),
        "top_minus_bottom_target": float(spread.mean()),
    }
