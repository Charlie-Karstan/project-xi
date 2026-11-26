# Project ξ

A nonlinear state-space framework for latent market regime forecasting and systematic multi-asset allocation.

**[Mathematical formulation and empirical evaluation (PDF)](docs/xi_research_note.pdf)**

## Overview

Project ξ investigates whether forecasting the latent market state 42 trading sessions ahead improves allocation across seven assets. The evaluation separates state prediction, asset ranking, and the net contribution of an active sleeve relative to its matched structural core.

## Results

| Matched evaluation, 2015–2020 | Result |
|---|---:|
| State endpoint MSE, Ξ vs. matched linear | 1.120381 vs. 1.165026 (3.83% lower) |
| Forecast observations / chronological folds | 1,396 / 4 |
| START_END mean daily rank IC | 0.0805 |
| After-cost Sharpe, full portfolio vs. no-signal core | 1.301 vs. 1.289 |
| Ξ sleeve annualized contribution / active information ratio | 0.62% / 0.61 |

Ξ reduced state MSE in two of four folds. Its active contribution was positive in three. Both Sharpe ratios use daily net returns after modeled 5 bps turnover costs and annualization by √252. The sleeve statistics use the difference between the full portfolio and core net returns.

| State forecast | Active sleeve |
|---|---|
| ![State MSE by fold](figures/state_mse_by_fold.png) | ![Cumulative active return](figures/cumulative_active_return.png) |

## Methodology

```mermaid
flowchart LR
    A[Market observations] --> B[IMM and Kalman filters]
    B --> C[Projected state and velocity]
    C --> D[Metric chart and endpoint forecast]
    D --> E[START_END asset scores]
    E --> F[Structural core and active sleeve]
```

**Filter and projection.** Two regime-specific Kalman filters mix their priors using a Markov transition matrix and update the regime weights from observation likelihoods. The [IMM](src/project_xi_core/imm.py) combines the posterior estimates as

$$
\widehat z_t=\sum_{j=1}^{2}p_{j,t}\widehat z_{j,t},\qquad
p_{j,t}=\Pr(J_t=j\mid Y_{1:t}).
$$

The [calibration-fitted adapter](src/project_xi_core/state_adapter.py) uses a two-row projection $P$, center $m$, and component scales $c$. Phase space contains position and one-session velocity:

$$
S_t=\operatorname{clip}_{[-3,3]}(3 P(\widehat z_t-m)\oslash c),
\qquad Z_t=(S_t,\ S_t-S_{t-1}).
$$

**State forecast.** The [local chart](src/project_xi_core/expert_forecast.py) averages saved phase metrics over admissible training rows and fixes the resulting $\overline M$ for that refit. The [geometry module](src/project_xi_core/geometry.py) contains the phase metric construction, chart operations, and response metric pullback. For row-vector inputs and diagonal training standard deviations $D$, the chart is

$$
x_t=(Z_t-\overline Z)D^{-1}(D\overline M D)^{1/2}.
$$

Chart coordinates are clipped at training quantiles during prediction. Two ridge experts fit the matured displacement $S_{t+42}-S_t$. The regularized logistic gate gives class probabilities $q_j(x_t)$, reweighted by training-selected temperature $T$:

$$
\widehat S_{t+42\mid t}=S_t+
\sum_{j=1}^{2}\frac{q_j(x_t)^{1/T}}{\sum_k q_k(x_t)^{1/T}}(b_j+B_jx_t^{\top}).
$$

**Response and allocation.** [START_END](src/project_xi_core/asset_response.py) fits a locally weighted quadratic ridge response using the start state, forecast endpoint and displacement. The [allocator](src/project_xi_core/active_allocation.py) converts asset scores to a covariance-aware direction $d_t$. The desired tilt for a nonzero-risk direction is

$$
u_t^{\mathrm{desired}}=0.01\,d_t/\sqrt{d_t^\top\Sigma_t d_t}.
$$

A zero-sum constraint, position bounds and 21-session half-life smoothing shape the realized tilt around the [anchored core](src/project_xi_core/structural_allocation.py). Net returns use lagged holdings and deduct turnover costs. The [pipeline](src/project_xi/pipeline.py) assembles the stages using the [model settings](configs/model.yaml).

## Installation and execution

Use Python 3.10.4 from the repository root.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
make demo
python -m pytest -q -rs
```

For the historical evaluation:

```sh
export XI_DATA_DIR="/path/to/authorized/xi-data"
make verify
make primary
make figures
make monitor
```

Generated results go to `outputs/`. `make monitor` executes the [diagnostics notebook](notebooks/xi_diagnostics.ipynb) without saving a second notebook.

## Reproducibility

- **Public:** The synthetic demo exercises the filter and endpoint forecaster with an identity metric and produces no investment performance estimates. Tests that require the historical bundle report skips when it is absent.
- **Historical recomputation:** `XI_DATA_DIR` points to a local directory with `raw/`, `processed/`, and `reference/`. The [checksum list](provenance/CHECKSUMS.sha256) authenticates the exact inputs. Raw price files use `Date` and `Adj Close` or `Close`. Returns are simple daily decimals, with USO supplying the oil-leg return. Verification recomputes the primary chain and reports `RESEARCH_RELEASE_VERIFIED = TRUE` on success.
- **Frozen artifacts:** The primary run uses saved phase metrics and economic inputs. Some comparators use stored forecasts or scores. The matched architecture comparison verifies a historical replay.

## Research figures

The [figures](figures/) cover state support, filtered regimes, forecast errors, asset response and portfolio attribution. `make figures` reads cached primary results. Use `python scripts/generate_figures.py --primary path/to/primary` for an alternate cache. The metric chart follows the 1,396-date evaluation calendar, while model refit blocks used a 1,417-date forecast calendar.

## Limitations

The gain is modest and uneven across folds. The evaluation covers January 2015 to August 2020. Overlapping 42-session targets induce serial dependence, so the forecast count does not represent 1,396 independent observations. Exact historical reproduction requires the authorized input bundle. An archived gate diagnostic was excluded because it could not be reconciled with the verified implementation.
