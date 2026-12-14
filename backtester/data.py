"""Price sources. Every loader returns a DatetimeIndex frame: open, high, low, close, volume."""
from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns=str.lower)
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    frame = frame[COLUMNS].dropna().sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("prices must be positive")
    return frame


def synthetic(days: int = 2520, seed: int = 7, start: str = "2015-01-02") -> pd.DataFrame:
    """Regime-switching random walk for demos and tests. NOT market data."""
    rng = np.random.default_rng(seed)
    regime = np.cumsum(rng.random(days) < 0.01) % 2
    drift = np.where(regime == 0, 0.0006, -0.0003)
    vol = np.where(regime == 0, 0.009, 0.017)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, vol)))
    previous = np.concatenate([[100.0], close[:-1]])
    open_ = previous * np.exp(rng.normal(0, 0.003, days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, days)))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": rng.integers(1e5, 1e6, days)},
        index=pd.bdate_range(start, periods=days),
    )


def from_csv(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = [c.lower() for c in frame.columns]
    return clean(frame.set_index(pd.to_datetime(frame.pop("date"))))


def from_yahoo(symbol: str, start: str = "2010-01-01") -> pd.DataFrame:
    """Split- and dividend-adjusted daily bars via the optional yfinance package."""
    import yfinance

    frame = yfinance.Ticker(symbol).history(start=start, auto_adjust=True)
    if frame.empty:
        raise ValueError(f"no data returned for {symbol}")
    frame.index = frame.index.tz_localize(None).normalize()
    return clean(frame)
