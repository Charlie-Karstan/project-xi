"""Price alignment, return construction, and no-lookahead setup."""

import pandas as pd


# 2) Align prices & compute simple returns
# =====================

def align_prices(px, anchor="SPX", require_all_assets_start=True, verbose=True):
    # # Align only using required assets to avoid accidental collapse
    # common_start = max(px[t].first_valid_index() for t in required_assets)
    # common_end   = min(px[t].last_valid_index()  for t in required_assets)

    # px = px.loc[common_start:common_end]

    # # Remove rows where required assets missing
    # px = px.dropna(subset=required_assets)

    # px = px.apply(pd.to_numeric, errors="coerce")
    # px = px.dropna()

    # print("Aligned price matrix:", px.shape)
    # print(common_start,common_end)

    # if len(px) < 20:
    #     raise ValueError("Insufficient overlapping history between required assets.")

    #--------

    ANCHOR = anchor
    if ANCHOR not in px.columns:
        raise ValueError(f"Anchor '{ANCHOR}' not found in px columns: {list(px.columns)}")

    if require_all_assets_start:
        first_valid = {column: px[column].first_valid_index() for column in px.columns}
        last_valid = {column: px[column].last_valid_index() for column in px.columns}
        if any(value is None for value in [*first_valid.values(), *last_valid.values()]):
            missing = [column for column in px.columns if first_valid[column] is None or last_valid[column] is None]
            raise ValueError(f"Loaded assets without usable price history: {missing}")
        common_start = max(first_valid.values())
        common_end = min(last_valid.values())
        if common_start > common_end:
            raise ValueError("Loaded assets do not share a common historical date range.")

    # Use SPX dates as the master calendar
    common_index = px[ANCHOR].dropna().index

    # Reindex everything to SPX calendar, forward-fill within each asset
    px = px.reindex(common_index).ffill()

    # Keep only rows where SPX exists.
    px = px.dropna(subset=[ANCHOR])

    # Project ξ is explicitly cross-asset: state fitting and trading begin only once
    # every loaded asset has an observed history. This prevents an early SPX-only era
    # from determining calibration parameters for the later multi-asset model.
    if require_all_assets_start:
        px = px.loc[common_start:common_end]
        complete_rows = px.dropna(how="any")
        if complete_rows.empty:
            raise ValueError("No common date range where all loaded assets are available.")
        px = px.loc[complete_rows.index[0]:complete_rows.index[-1]].dropna(how="any")

    if verbose:
        print("Aligned price panel:", px.shape, "| range:", px.index.min().date(), "→", px.index.max().date())
        if require_all_assets_start:
            print("All-assets common modeling start:", px.index.min().date())
        print("NaN counts (non-anchor assets may be NaN early):")
        print(px.isna().sum().sort_values(ascending=False).head(20))

    return px


def compute_returns(px, anchor="SPX", return_proxy_map=None, verbose=True):
    # ---- FIX: force px to be numeric ----
    px = px.copy()

    # Loader already strips comma formatting, but keep a second numeric pass for safety.
    for c in px.columns:
        px[c] = pd.to_numeric(px[c], errors="coerce")

    # optional but recommended: sort index + drop rows where ALL assets are NaN
    px = px.sort_index()
    px = px.dropna(how="all")

    # Do not implicitly pad through NaNs here; missing data should stay missing.
    rets = px.pct_change(fill_method=None)

    # Portfolio returns must come from investable, strictly positive price
    # series. A raw commodity level can cross zero (WTI did in April 2020), in
    # which case pct_change produces returns below -100% and is not an
    # investable P&L. Preserve the economic OIL leg but source its returns from
    # the configured investable proxy already present in the panel.
    return_proxy_map = {} if return_proxy_map is None else dict(return_proxy_map)
    active_proxy_map = {}
    proxy_diagnostics = {}
    for target, proxy in return_proxy_map.items():
        if target not in rets.columns:
            raise ValueError(f"Return proxy target '{target}' is not present in the price panel.")
        if proxy not in rets.columns:
            raise ValueError(f"Return proxy source '{proxy}' for '{target}' is not present in the price panel.")
        if bool((px[proxy].dropna() <= 0.0).any()):
            raise ValueError(f"Return proxy source '{proxy}' for '{target}' contains non-positive prices.")
        raw_target_returns = rets[target].copy()
        proxy_returns = rets[proxy]
        if bool((proxy_returns.dropna() <= -1.0).any()):
            raise ValueError(f"Return proxy source '{proxy}' for '{target}' contains returns at or below -100%.")
        rets[target] = proxy_returns
        active_proxy_map[target] = proxy
        proxy_diagnostics[target] = {
            "proxy": proxy,
            "raw_nonpositive_price_count": int((px[target].dropna() <= 0.0).sum()),
            "raw_return_le_minus_one_count": int((raw_target_returns.dropna() <= -1.0).sum()),
            "proxy_return_min": float(proxy_returns.min()),
        }

    invalid_simple_returns = {
        column: int((rets[column].dropna() <= -1.0).sum())
        for column in rets.columns
        if bool((rets[column].dropna() <= -1.0).any())
    }
    if invalid_simple_returns:
        raise ValueError(
            "Non-investable simple returns at or below -100% remain after proxy mapping: "
            f"{invalid_simple_returns}. Configure an investable return proxy instead of clipping returns."
        )
    rets.attrs["investable_return_proxies"] = active_proxy_map
    rets.attrs["investable_return_proxy_diagnostics"] = proxy_diagnostics

    # Keep the full SPX range; don't drop rows just because other assets are NaN early
    rets = rets.dropna(subset=[anchor])

    if verbose:
        print("Return matrix:", rets.shape, "| range:", rets.index.min().date(), "→", rets.index.max().date())
        if active_proxy_map:
            print("Investable return proxies:", active_proxy_map)
        print(px.dtypes)
        print(px.head())

    if rets.empty:
        raise ValueError("rets is empty — SPX returns could not be computed.")

    return px, rets


# WALL: strict no-lookahead configuration
# =====================

def configure_no_lookahead(rets, strict_no_lookahead=True, calib_end=None, calib_fraction=0.35, verbose=True):
    STRICT_NO_LOOKAHEAD = bool(strict_no_lookahead)

    # Pick a calibration cutoff (everything <= CALIB_END is allowed for fitting parameters)
    # Choose something like first 30–40% of the sample
    if calib_end is None:
        CALIB_END = rets.index[int(len(rets) * float(calib_fraction))]  # auto cutoff
    else:
        CALIB_END = calib_end

    CALIB_END = pd.Timestamp(CALIB_END)
    if verbose:
        print("Calibration ends at:", CALIB_END.date(), "| Trading starts after:", CALIB_END.date())

    return STRICT_NO_LOOKAHEAD, CALIB_END
