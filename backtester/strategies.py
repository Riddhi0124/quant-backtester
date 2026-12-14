"""Strategies map price history to a target weight per bar.

Contract: the weight at row t may only use data up to and including the close of t.
The engine decides when that weight can actually be traded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma_crossover(prices: pd.DataFrame, fast: int = 20, slow: int = 100, allow_short: bool = False) -> pd.Series:
    if not 1 <= fast < slow:
        raise ValueError("need 1 <= fast < slow")
    close = prices["close"]
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    weight = np.where(f > s, 1.0, -1.0 if allow_short else 0.0)
    return pd.Series(weight, index=close.index).where(s.notna(), 0.0)


def momentum(prices: pd.DataFrame, lookback: int = 126, allow_short: bool = False) -> pd.Series:
    """Time-series momentum: hold the sign of the trailing return."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    trailing = prices["close"].pct_change(lookback)
    weight = np.where(trailing > 0, 1.0, -1.0 if allow_short else 0.0)
    return pd.Series(weight, index=prices.index).where(trailing.notna(), 0.0)


def mean_reversion(prices: pd.DataFrame, window: int = 20, entry_z: float = 1.5, exit_z: float = 0.0,
                   allow_short: bool = False) -> pd.Series:
    """Buy when price is entry_z deviations below its rolling mean; exit at exit_z."""
    if window < 2 or entry_z <= exit_z:
        raise ValueError("need window >= 2 and entry_z > exit_z")
    close = prices["close"]
    std = close.rolling(window).std()
    z = (close - close.rolling(window).mean()) / std.replace(0.0, np.nan)
    held, out = 0.0, []
    for value in z.to_numpy():
        if np.isnan(value):
            held = 0.0
        else:
            # Close an open position first, then look for a new entry.
            if (held > 0 and value >= -exit_z) or (held < 0 and value <= exit_z):
                held = 0.0
            if held == 0.0:
                if value <= -entry_z:
                    held = 1.0
                elif allow_short and value >= entry_z:
                    held = -1.0
        out.append(held)
    return pd.Series(out, index=close.index)


STRATEGIES = {"sma_crossover": sma_crossover, "momentum": momentum, "mean_reversion": mean_reversion}

DEFAULT_GRIDS = {
    "sma_crossover": {"fast": [10, 20, 50], "slow": [100, 150, 200]},
    "momentum": {"lookback": [21, 63, 126, 252]},
    "mean_reversion": {"window": [10, 20, 40], "entry_z": [1.0, 1.5, 2.0]},
}
