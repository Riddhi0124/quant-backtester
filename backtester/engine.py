"""Vectorised daily backtest with next-open execution and proportional costs."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Costs:
    commission_bps: float = 1.0
    slippage_bps: float = 5.0

    @property
    def rate(self) -> float:
        return (self.commission_bps + self.slippage_bps) / 10_000


def run_backtest(prices: pd.DataFrame, target: pd.Series, costs: Costs = Costs()) -> pd.DataFrame:
    """Simulate target weights.

    A weight decided at the close of t-1 is traded at the open of t. So on day t the
    overnight move (close t-1 -> open t) belongs to the old position and the intraday
    move (open t -> close t) to the new one. Weights are treated as constant between
    trades (drift within a position is ignored).
    """
    if not prices.index.equals(target.index):
        raise ValueError("prices and target must share an index")
    held = target.shift(1).fillna(0.0)          # position after today's open
    previous = held.shift(1).fillna(0.0)        # position carried overnight
    overnight = (prices["open"] / prices["close"].shift(1) - 1).fillna(0.0)
    intraday = prices["close"] / prices["open"] - 1
    turnover = (held - previous).abs()
    cost = turnover * costs.rate
    net = (1 + previous * overnight) * (1 - cost) * (1 + held * intraday) - 1
    equity = (1 + net).cumprod()
    return pd.DataFrame({
        "position": held, "turnover": turnover, "cost": cost, "returns": net,
        "equity": equity, "drawdown": equity / equity.cummax().clip(lower=1.0) - 1,
    })
