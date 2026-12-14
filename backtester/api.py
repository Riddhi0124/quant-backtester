from __future__ import annotations

import math
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import db
from .engine import Costs, run_backtest
from .metrics import summarize
from .strategies import STRATEGIES
from .validation import walk_forward

Strategy = Literal["sma_crossover", "momentum", "mean_reversion"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init()
    yield


app = FastAPI(title="Quant Backtester", lifespan=lifespan)


class Common(BaseModel):
    symbol: str = Field(min_length=1, max_length=12)
    strategy: Strategy = "sma_crossover"
    start: date | None = None
    end: date | None = None
    commission_bps: float = Field(1.0, ge=0, le=500)
    slippage_bps: float = Field(5.0, ge=0, le=500)
    allow_short: bool = False


class BacktestRequest(Common):
    params: dict[str, float] = {}


class WalkForwardRequest(Common):
    train_days: int = Field(756, ge=252, le=2520)
    test_days: int = Field(126, ge=21, le=504)


def _prices(req: Common):
    frame = db.load_prices(req.symbol.upper(), req.start, req.end)
    if len(frame) < 30:
        raise HTTPException(404, f"not enough data for {req.symbol}")
    return frame


def _finite(metrics: dict) -> dict:
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in metrics.items()}


def _curve(result, benchmark):
    return [
        {"date": str(d.date()), "equity": e, "benchmark": b, "drawdown": dd}
        for d, e, b, dd in zip(result.index, result["equity"], benchmark, result["drawdown"])
    ]


def _benchmark(prices, index, costs):
    """Buy and hold over exactly the same days, paying the same entry cost."""
    import pandas as pd

    first = prices.index.get_loc(index[0])
    window = prices.iloc[max(first - 1, 0):]
    held = run_backtest(window, pd.Series(1.0, index=window.index), costs).loc[index]
    held["equity"] = (1 + held["returns"]).cumprod()
    return held


@app.get("/api/symbols")
def list_symbols():
    return db.symbols()


@app.post("/api/backtest")
def backtest(req: BacktestRequest):
    prices = _prices(req)
    costs = Costs(req.commission_bps, req.slippage_bps)
    params = {k: int(v) if k in {"fast", "slow", "lookback", "window"} else v for k, v in req.params.items()}
    try:
        target = STRATEGIES[req.strategy](prices, allow_short=req.allow_short, **params)
    except (TypeError, ValueError) as error:
        raise HTTPException(422, str(error))
    result = run_backtest(prices, target, costs)
    bench = _benchmark(prices, result.index, costs)
    metrics = _finite(summarize(result))
    run_id = db.save_run(req.symbol.upper(), "backtest", req.model_dump(mode="json"), metrics)
    return {"run_id": run_id, "metrics": metrics, "benchmark": _finite(summarize(bench)),
            "curve": _curve(result, bench["equity"])}


@app.post("/api/walkforward")
def walkforward(req: WalkForwardRequest):
    prices = _prices(req)
    costs = Costs(req.commission_bps, req.slippage_bps)
    try:
        out = walk_forward(prices, req.strategy, req.train_days, req.test_days, costs,
                           allow_short=req.allow_short)
    except ValueError as error:
        raise HTTPException(422, str(error))
    result = out["result"]
    bench = _benchmark(prices, result.index, costs)
    metrics = _finite(out["metrics"])
    run_id = db.save_run(req.symbol.upper(), "walkforward", req.model_dump(mode="json"), metrics)
    return {"run_id": run_id, "metrics": metrics, "benchmark": _finite(summarize(bench)),
            "curve": _curve(result, bench["equity"]), "folds": out["folds"],
            "mean_in_sample_sharpe": out["mean_in_sample_sharpe"],
            "candidates_tried": out["candidates_tried"]}
