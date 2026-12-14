from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe(returns: pd.Series, risk_free: float = 0.0) -> float:
    excess = returns - risk_free / TRADING_DAYS
    std = excess.std(ddof=1)
    if not std > 1e-12:
        return 0.0
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns).cumprod()
    return float((equity / equity.cummax().clip(lower=1.0) - 1).min())


def sharpe_confidence_interval(returns: pd.Series, block: int = 21, samples: int = 1000,
                               seed: int = 0) -> tuple[float, float]:
    """95% interval from a circular block bootstrap (keeps short-range autocorrelation)."""
    values = returns.to_numpy()
    n = len(values)
    if n < 2 * block:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(samples, int(np.ceil(n / block))))
    index = (starts[:, :, None] + np.arange(block)).reshape(samples, -1)[:, :n] % n
    draws = values[index]
    std = draws.std(axis=1, ddof=1)
    ratios = np.divide(draws.mean(axis=1), std, out=np.zeros(samples), where=std > 1e-12) * np.sqrt(TRADING_DAYS)
    low, high = np.quantile(ratios, [0.025, 0.975])
    return (float(low), float(high))


def summarize(result: pd.DataFrame) -> dict:
    returns = result["returns"]
    years = len(returns) / TRADING_DAYS
    final = float((1 + returns).prod())
    cagr = final ** (1 / years) - 1 if final > 0 else -1.0
    downside = float(np.sqrt((returns.clip(upper=0) ** 2).mean()))
    mdd = max_drawdown(returns)
    invested = returns[result["position"] != 0]
    low, high = sharpe_confidence_interval(returns)
    return {
        "total_return": final - 1,
        "cagr": cagr,
        "volatility": float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(returns),
        "sharpe_ci_low": low,
        "sharpe_ci_high": high,
        "sortino": float(returns.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 1e-12 else 0.0,
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else 0.0,
        "exposure": float((result["position"] != 0).mean()),
        "annual_turnover": float(result["turnover"].sum() / years),
        "trades": int((result["turnover"] > 0).sum()),
        "win_rate": float((invested > 0).mean()) if len(invested) else 0.0,
        "total_costs": float(result["cost"].sum()),
    }
