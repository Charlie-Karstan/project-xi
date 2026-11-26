"""CSV loading mechanics from the original notebook."""

from pathlib import Path

import pandas as pd

from .config import DATA_DIR, OPTIONAL_ASSETS, REQUIRED_ASSETS


# 1) Load CSVs (robust)
# =====================

def load_price(ticker, data_dir=None):
    data_dir = Path(DATA_DIR if data_dir is None else data_dir)
    file = data_dir / f"{ticker}.csv"
    if not file.exists():
        return None

    df = pd.read_csv(file, encoding="utf-8-sig")
    if "Date" not in df.columns:
        raise ValueError(f"{ticker}.csv missing Date column")
    try:
        df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    except (TypeError, ValueError):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.set_index("Date").sort_index()

    if "Adj Close" in df.columns:
        price = df["Adj Close"]
    elif "Close" in df.columns:
        price = df["Close"]
    else:
        raise ValueError(f"{ticker}.csv missing Close/Adj Close column")

    # Some CSVs store prices like '1,096.70'. Clean to numeric before any alignment / fill.
    price = price.astype(str).str.replace(",", "", regex=False)
    price = pd.to_numeric(price, errors="coerce")
    return price.rename(ticker)


def load_price_panel(data_dir=None, required_assets=None, optional_assets=None, verbose=True):
    data_dir = Path(DATA_DIR if data_dir is None else data_dir)
    required_assets = list(REQUIRED_ASSETS if required_assets is None else required_assets)
    optional_assets = list(OPTIONAL_ASSETS if optional_assets is None else optional_assets)

    prices = {}

    # Required assets
    for t in required_assets:
        s = load_price(t, data_dir=data_dir)
        if s is None:
            raise ValueError(f"Missing required file: {t}.csv")
        prices[t] = s

    # Optional assets
    for t in optional_assets:
        s = load_price(t, data_dir=data_dir)
        if s is not None:
            prices[t] = s

    px = pd.concat(prices.values(), axis=1)
    px.columns = list(prices.keys())

    if verbose:
        print("Raw price matrix:", px.shape)

    return px, prices
