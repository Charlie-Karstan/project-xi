"""Feature vector mechanics for the IMM observation model."""

import numpy as np
import pandas as pd


# 4) Feature vector y_t
# =====================

def add_feature(feat, name, series):
    if series is not None:
        feat[name] = series


def roll_sum(s, w): return s.rolling(w).sum()
def roll_std(s, w): return s.rolling(w).std(ddof=0)


def build_features(
    rets,
    px,
    sig_spx,
    strict_no_lookahead=True,
    calib_end=None,
):
    feat = pd.DataFrame(index=rets.index)

    # 1) Equity Momentum
    feat["r_spx_1d"] = rets["SPX"]
    add_feature(feat, "r_spx_5d", roll_sum(rets["SPX"], 5))
    add_feature(feat, "r_spx_21d", roll_sum(rets["SPX"], 21))

    # 2) Cross-Asset Risk
    if "TLT" in rets:
        add_feature(feat, "spx_tlt", rets["SPX"] - rets["TLT"])
    if "IEF" in rets:
        add_feature(feat, "spx_ief", rets["SPX"] - rets["IEF"])
    if "SHY" in rets:
        add_feature(feat, "spx_shy", rets["SPX"] - rets["SHY"])

    if "HYG" in rets and "LQD" in rets:
        add_feature(feat, "hyg_lqd", rets["HYG"] - rets["LQD"])
    if "HYG" in rets and "IEF" in rets:
        add_feature(feat, "hyg_ief", rets["HYG"] - rets["IEF"])

    if "XLF" in rets:
        add_feature(feat, "xlf_spx", rets["XLF"] - rets["SPX"])

    # 3) Volatility
    add_feature(feat, "sig_spx", sig_spx)
    add_feature(feat, "d_sig_spx", sig_spx.diff())
    add_feature(feat, "rv_spx_21", roll_std(rets["SPX"], 21))
    add_feature(feat, "rv_spx_63", roll_std(rets["SPX"], 63))

    if "VIX" in rets:
        vix = px["VIX"]
        add_feature(feat, "log_vix", np.log(vix.clip(lower=1e-6)))
        add_feature(feat, "dvix", vix.diff())
        add_feature(feat, "vix_chg_5d", vix.diff(5))
        imp_daily = (vix/100.0) / np.sqrt(252.0)
        add_feature(feat, "imp_garch", imp_daily - sig_spx)

    # 4) Curve
    if "TLT" in rets and "SHY" in rets:
        add_feature(feat, "tlt_shy", rets["TLT"] - rets["SHY"])
    if "IEF" in rets and "SHY" in rets:
        add_feature(feat, "ief_shy", rets["IEF"] - rets["SHY"])
    if "TLT" in rets and "IEF" in rets:
        add_feature(feat, "tlt_ief", rets["TLT"] - rets["IEF"])

    # 5) Dollar
    if "DXY" in rets:
        add_feature(feat, "dxy_5d", roll_sum(rets["DXY"], 5))
        add_feature(feat, "dxy_21d", roll_sum(rets["DXY"], 21))

    # 6) Commodities
    if "OIL" in rets:
        add_feature(feat, "oil_5d", roll_sum(rets["OIL"], 5))
        add_feature(feat, "oil_21d", roll_sum(rets["OIL"], 21))
    if "GOLD" in rets:
        add_feature(feat, "gold_spx", rets["GOLD"] - rets["SPX"])
        if "DXY" in rets:
            add_feature(feat, "gold_dxy", rets["GOLD"] - rets["DXY"])
    if "SILVER" in rets:
        add_feature(feat, "silver_spx", rets["SILVER"] - rets["SPX"])
        if "DXY" in rets:
            add_feature(feat, "silver_dxy", rets["SILVER"] - rets["DXY"])

    # Clean
    feat = feat.replace([np.inf, -np.inf], np.nan)
    CORE = ["r_spx_1d", "r_spx_5d", "r_spx_21d", "sig_spx", "d_sig_spx", "rv_spx_21", "rv_spx_63"]
    CORE = [c for c in CORE if c in feat.columns]
    feat = feat.dropna(subset=CORE)   # only require core to exist

    OPTIONAL = [c for c in feat.columns if c not in CORE]
    feat[OPTIONAL] = feat[OPTIONAL].ffill()   # causal fill
    # optional: neutral fill remaining NaNs with 0 (after standardization it’s fine)

    feat = feat.loc[:, feat.std(ddof=0) > 0]

    # -- Lookahead-Prevention --
    if strict_no_lookahead:
        feat_fit = feat.loc[:calib_end]
        mu = feat_fit.mean()
        sigma = feat_fit.std(ddof=0)
    else:
        mu = feat.mean()
        sigma = feat.std(ddof=0)
    sigma = sigma.replace(0, 1.0)
    # --

    feat_z = (feat - mu) / sigma
    OPTIONAL = [c for c in feat.columns if c not in CORE]
    feat_z[OPTIONAL] = feat_z[OPTIONAL].fillna(0.0)

    feat_z = feat_z.dropna(subset=CORE)

    fit_stats = {"CORE": CORE, "OPTIONAL": OPTIONAL, "mu": mu, "sigma": sigma}
    return feat, feat_z, fit_stats
