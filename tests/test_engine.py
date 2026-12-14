import numpy as np
import pandas as pd
import pytest

from backtester.data import synthetic
from backtester.engine import Costs, run_backtest
from backtester.metrics import max_drawdown, sharpe, sharpe_confidence_interval
from backtester.strategies import DEFAULT_GRIDS, STRATEGIES
from backtester.validation import walk_forward

FREE = Costs(0, 0)


def bars(opens, closes):
    index = pd.bdate_range("2024-01-01", periods=len(opens))
    return pd.DataFrame({"open": opens, "high": np.maximum(opens, closes), "low": np.minimum(opens, closes),
                         "close": closes, "volume": 1.0}, index=index)


def test_signal_trades_at_next_open():
    prices = bars([10, 20, 30], [10, 22, 33])
    result = run_backtest(prices, pd.Series(1.0, index=prices.index), FREE)
    assert result["returns"].iloc[0] == 0            # nothing held on the signal day
    assert result["returns"].iloc[1] == pytest.approx(0.10)   # 20 -> 22, the 10 -> 20 gap is missed
    assert result["returns"].iloc[2] == pytest.approx(0.50)   # 22 -> 33 held all day


def test_costs_charged_on_every_change():
    prices = bars([10] * 5, [10] * 5)
    target = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0], index=prices.index)
    result = run_backtest(prices, target, Costs(commission_bps=10, slippage_bps=0))
    assert result["turnover"].tolist() == [0, 1, 0, 1, 0]
    assert result["equity"].iloc[-1] == pytest.approx(0.999 ** 2)


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_no_lookahead(name):
    """Deleting the future must not change any earlier signal."""
    prices = synthetic(600)
    params = {k: v[0] for k, v in DEFAULT_GRIDS[name].items()}
    full = STRATEGIES[name](prices, allow_short=True, **params)
    for cut in (150, 333, 500):
        pd.testing.assert_series_equal(STRATEGIES[name](prices.iloc[:cut], allow_short=True, **params), full.iloc[:cut])


def test_metrics_on_known_values():
    returns = pd.Series([0.10, -0.50, 0.20])
    assert max_drawdown(returns) == pytest.approx(-0.50)
    assert sharpe(pd.Series([0.01] * 10)) == 0.0
    low, high = sharpe_confidence_interval(pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 1000)))
    assert low < high


def test_walk_forward_is_out_of_sample():
    prices = synthetic(1500)
    out = walk_forward(prices, "momentum", train_days=504, test_days=126)
    assert out["result"].index[0] == prices.index[504]
    assert len(out["result"]) == 1500 - 504
    # Changing data inside the last test window cannot change earlier folds.
    changed = prices.copy()
    changed.iloc[-50:, :4] *= 1.5
    again = walk_forward(changed, "momentum", train_days=504, test_days=126)
    assert again["folds"][:-1] == out["folds"][:-1]
    pd.testing.assert_series_equal(again["result"]["returns"].iloc[:-50], out["result"]["returns"].iloc[:-50])
