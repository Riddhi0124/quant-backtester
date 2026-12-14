"""Walk-forward testing: choose parameters on the past, score them on the unseen future."""
from __future__ import annotations

from itertools import product

import pandas as pd

from .engine import Costs, run_backtest
from .metrics import sharpe, summarize
from .strategies import DEFAULT_GRIDS, STRATEGIES


def parameter_sets(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, values)) for values in product(*(grid[k] for k in keys))]


def walk_forward(prices: pd.DataFrame, strategy: str, train_days: int = 756, test_days: int = 126,
                 costs: Costs = Costs(), grid: dict | None = None, allow_short: bool = False) -> dict:
    if train_days < 2 or test_days < 1:
        raise ValueError("train_days must be >= 2 and test_days >= 1")
    if len(prices) < train_days + test_days:
        raise ValueError(f"need at least {train_days + test_days} bars, got {len(prices)}")
    build = STRATEGIES[strategy]
    candidates = parameter_sets(grid or DEFAULT_GRIDS[strategy])
    # Signals are causal, so computing them once over the full history leaks nothing
    # and gives every test window a properly warmed-up indicator.
    signals = [build(prices, allow_short=allow_short, **p) for p in candidates]
    returns = [run_backtest(prices, s, costs)["returns"] for s in signals]

    stitched = pd.Series(0.0, index=prices.index)
    folds = []
    for start in range(train_days, len(prices), test_days):
        end = min(start + test_days, len(prices))
        train = slice(start - train_days, start)
        scores = [sharpe(r.iloc[train]) for r in returns]
        best = max(range(len(scores)), key=scores.__getitem__)
        # A weight at t trades on t+1, so the test window's signals start one bar early.
        stitched.iloc[start - 1:end - 1] = signals[best].iloc[start - 1:end - 1]
        folds.append({
            "test_start": str(prices.index[start].date()),
            "test_end": str(prices.index[end - 1].date()),
            "params": candidates[best],
            "in_sample_sharpe": scores[best],
            "out_of_sample_sharpe": sharpe(returns[best].iloc[start:end]),
        })

    # One continuous simulation, so switching parameters between folds pays costs too.
    oos = prices.iloc[train_days - 1:]
    result = run_backtest(oos, stitched.loc[oos.index], costs).iloc[1:]
    result["equity"] = (1 + result["returns"]).cumprod()
    result["drawdown"] = result["equity"] / result["equity"].cummax().clip(lower=1.0) - 1
    return {
        "result": result,
        "folds": folds,
        "metrics": summarize(result),
        "mean_in_sample_sharpe": float(sum(f["in_sample_sharpe"] for f in folds) / len(folds)),
        "candidates_tried": len(candidates),
    }
