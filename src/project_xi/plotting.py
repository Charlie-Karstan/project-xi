"""Plots derived from saved research results."""

import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


BLUE = "#1f5a92"
RED = "#b24a3a"


def cumulative_return(return_series, label=None, ax=None):
    ax = plt.gca() if ax is None else ax
    ((1.0 + return_series.fillna(0.0)).cumprod() - 1.0).plot(ax=ax, label=label)
    return ax


def drawdown(return_series, label=None, ax=None):
    ax = plt.gca() if ax is None else ax
    wealth = (1.0 + return_series.fillna(0.0)).cumprod()
    (wealth / wealth.cummax() - 1.0).plot(ax=ax, label=label)
    return ax


def _read_csv(path, header=0):
    return pd.read_csv(path, index_col=0, parse_dates=True, header=header)


def _axes(size=(6.5, 3.4), grid=True):
    figure, axis = plt.subplots(figsize=size, layout="constrained")
    if grid:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.20, linewidth=0.6)
    return figure, axis


def _dates(axis, label="Date"):
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axis.xaxis_date()
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axis.set_xlabel(label)


def _save(figure, destination, stem, names):
    name = f"{stem}.png"
    figure.savefig(destination / name, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    names.append(name)


def _loss_data(actual, forecasts, dates):
    actual = actual.reindex(dates)
    losses = pd.DataFrame({
        label: (forecasts[model].reindex(dates) - actual).pow(2).mean(axis=1, skipna=False)
        for model, label in (("XI", "Xi"), ("LINEAR", "Matched linear"))
    })
    if losses.isna().any().any():
        raise ValueError("State forecasts and realised targets must cover every evaluation date.")
    return losses


def _loss_bars(losses, xlabel, counts=None):
    figure, axis = _axes()
    losses.plot.bar(ax=axis, color=[BLUE, RED], rot=0, width=0.72)
    axis.set(xlabel=xlabel, ylabel="State endpoint MSE", ylim=(0, losses.max().max() * 1.22))
    axis.legend(loc="upper left", frameon=False)
    if counts is not None:
        for position, count in enumerate(counts):
            axis.text(position, losses.iloc[position].max() * 1.035, f"n={count:,}",
                      ha="center", va="bottom", fontsize=8)
    return figure


def _state_figures(context, coefficients, dates, losses, folds, destination, names):
    figure, axis = _axes((6.5, 4.5), grid=False)
    density = axis.hexbin(context.s1, context.s2, gridsize=52, mincnt=1, cmap="Blues", linewidths=0.12)
    figure.colorbar(density, ax=axis, pad=0.02, label="Visitation count")
    axis.plot(context.s1, context.s2, color="0.25", alpha=0.17, linewidth=0.45, label="Filtered trajectory")
    flagged = context.loc[context.p_stress.ge(0.5)]
    axis.scatter(flagged.s1, flagged.s2, s=12, marker="x", color=RED, linewidths=0.7,
                 label=r"$p_{\mathrm{stress}} \geq 0.5$")
    axis.set(xlabel=r"$S_{t,1}$", ylabel=r"$S_{t,2}$")
    axis.legend(loc="lower right", frameon=True)
    _save(figure, destination, "state_support", names)

    figure, axis = _axes()
    axis.plot(context.p_stress.dropna(), color=RED)
    axis.axvspan(dates.min(), dates.max(), color=BLUE, alpha=0.09, label="Evaluation window")
    axis.set(ylabel="Posterior stress probability", ylim=(0, 1))
    _dates(axis)
    axis.legend(frameon=False)
    _save(figure, destination, "imm_stress_probability", names)

    figure, axis = _axes()
    for column, color in zip(coefficients, (BLUE, "#4b7f52", "#a8631e", "#805ca6")):
        axis.step(coefficients.index, coefficients[column], where="post",
                  color=color, label=f"$A_{{{column[1:]}}}$")
    axis.set(ylabel="Diagonal metric coefficient", yscale="log")
    _dates(axis, "Evaluation block start")
    axis.legend(ncol=4, loc="center", frameon=False)
    _save(figure, destination, "metric_coefficients", names)

    fold_losses = pd.DataFrame({number: losses.loc[fold].mean()
                                for number, fold in enumerate(folds, start=1)}).T
    _save(_loss_bars(fold_losses, "Chronological evaluation fold"), destination, "state_mse_by_fold", names)

    stress = context.p_stress.reindex(dates)
    magnitude = context.transition_size.reindex(dates)
    low, high = magnitude.quantile([1 / 3, 2 / 3])
    groups = {
        "IMM calm": stress < 0.5,
        "IMM stress": stress >= 0.5,
        "Small": magnitude <= low,
        "Medium": (magnitude > low) & (magnitude <= high),
        "Large": magnitude > high,
    }
    group_losses = pd.DataFrame({label: losses.loc[mask].mean() for label, mask in groups.items()}).T
    _save(_loss_bars(group_losses, "Regime or transition size", [mask.sum() for mask in groups.values()]),
          destination, "state_mse_by_regime", names)


def _response_figures(scores, targets, destination, names):
    complete = scores.notna().all(axis=1) & targets.notna().all(axis=1)
    daily_rank_ic = scores.loc[complete].rank(axis=1).corrwith(targets.loc[complete].rank(axis=1), axis=1)
    rolling = daily_rank_ic.rolling(252, min_periods=126).mean()
    figure, axis = _axes()
    axis.plot(rolling.index, rolling, color=BLUE)
    axis.axhline(0, color="#424a55", linewidth=0.7)
    axis.axhline(daily_rank_ic.mean(), color="#667085", linestyle="--", label="Full-sample mean")
    axis.set_ylabel("Rolling 252-session rank IC")
    _dates(axis, "Forecast date")
    axis.legend(frameon=False)
    _save(figure, destination, "rolling_rank_ic", names)

    correlation = scores.corrwith(targets).sort_values()
    figure, axis = _axes((6.5, 3.8), grid=False)
    axis.barh(correlation.index, correlation, color=[RED if value < 0 else BLUE for value in correlation])
    axis.axvline(0, color="#424a55", linewidth=0.7)
    axis.set(xlabel="Pearson correlation: Xi score vs. matured target", ylabel="Asset")
    _save(figure, destination, "asset_response_correlation", names)


def _portfolio_figures(active, tilts, folds, metrics, destination, names):
    figure, axis = _axes()
    axis.plot(active.index, active.cumsum(), color=BLUE)
    axis.axhline(0, color="#424a55", linewidth=0.7)
    for fold in folds[:-1]:
        axis.axvline(fold[-1], color="#a4acb7", linestyle="--", linewidth=0.65)
    axis.set_ylabel("Cumulative active return (arithmetic)")
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.text(0.035, 0.96, f"Annual active return {metrics['active_return_annual']:.2%}\n"
              f"Active IR {metrics['active_ir']:.3f}\n{metrics['positive_folds']}/4 positive folds",
              transform=axis.transAxes, va="top", fontsize=9)
    _dates(axis)
    _save(figure, destination, "cumulative_active_return", names)

    information_ratios = [active.loc[fold].mean() / active.loc[fold].std(ddof=1) * np.sqrt(252)
                          for fold in folds]
    figure, axis = _axes()
    axis.bar(range(1, 5), information_ratios, color=[RED if ir < 0 else BLUE for ir in information_ratios])
    axis.axhline(0, color="#424a55", linewidth=0.7)
    axis.set(xticks=range(1, 5), xlabel="Chronological portfolio fold", ylabel="Annualised active IR")
    _save(figure, destination, "active_information_ratio", names)

    figure, axis = _axes((6.5, 3.8), grid=False)
    time = mdates.date2num(tilts.index)
    edges = np.r_[time, time[-1] + max(np.median(np.diff(time)), 1)]
    limit = np.abs(tilts.to_numpy()).max()
    heatmap = axis.pcolormesh(edges, np.arange(len(tilts.columns) + 1), tilts.to_numpy().T,
                             cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
    axis.set_yticks(np.arange(len(tilts.columns)) + 0.5, tilts.columns)
    axis.set_ylabel("Asset")
    _dates(axis)
    figure.colorbar(heatmap, ax=axis, pad=0.025, label="Smoothed active weight",
                    format=PercentFormatter(xmax=1))
    _save(figure, destination, "active_weight_tilts", names)


def generate_research_figures(primary, destination):
    """Render research figures from cached primary results."""
    try:
        context = _read_csv(primary / "figure_state_context.csv")
        coefficients = _read_csv(primary / "figure_metric_coefficients.csv")
        targets = _read_csv(primary / "figure_response_targets.csv")
        forecasts = _read_csv(primary / "state_forecasts.csv", header=[0, 1])
        actual = _read_csv(primary / "realised_state_targets.csv")
        scores = _read_csv(primary / "start_end_scores.csv")
        active = _read_csv(primary / "active_returns.csv")["active_return"]
        tilts = _read_csv(primary / "active_tilts.csv")
        metrics = json.loads((primary / "metrics.json").read_text())["portfolio"]
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Figure inputs are incomplete. Run 'make primary' once. {error}") from error

    dates = active.index
    if not dates.equals(targets.index) or not dates.equals(tilts.index) or not dates.is_unique:
        raise ValueError("The figure inputs do not share the same unique evaluation dates.")
    folds = np.array_split(dates, 4)
    losses = _loss_data(actual, forecasts, dates)
    destination.mkdir(parents=True, exist_ok=True)
    names = []
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.facecolor": "white", "savefig.dpi": 300}):
        _state_figures(context, coefficients, dates, losses, folds, destination, names)
        _response_figures(scores.reindex(dates), targets, destination, names)
        _portfolio_figures(active, tilts, folds, metrics, destination, names)
    return names
