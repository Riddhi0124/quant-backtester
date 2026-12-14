# Quant Backtester

Daily-bar strategy backtester: Python/pandas engine, PostgreSQL storage, FastAPI, React dashboard.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
```bash
createdb quant_backtester && .venv/bin/python -m backtester.load synthetic SYNTH
```
```bash
.venv/bin/uvicorn backtester.api:app --port 8000
```
```bash
cd web && npm install && npm run dev
```

Real data: `.venv/bin/pip install yfinance`, then `.venv/bin/python -m backtester.load yahoo SPY QQQ`,
or import your own file (`date,open,high,low,close,volume`) with `load csv SYMBOL file.csv`.

## How it avoids fooling itself

- **No look-ahead:** a signal from the close of day t trades at the open of t+1. A test deletes
  future bars and checks that earlier signals do not change.
- **Costs:** commission and slippage in basis points on every position change.
- **Walk-forward:** parameters are picked on the trailing 3 years by Sharpe, then applied to the next
  6 months. Only those unseen stretches are reported.
- **Uncertainty:** 95% block-bootstrap interval on Sharpe, and the number of parameter sets tried.
- **Fair benchmark:** buy-and-hold over the same days with the same cost model.

## Known limitations

Daily bars only; one asset at a time; no borrow fees, financing or market impact; weights do not
drift between trades; symbols you pick today carry survivorship bias. The `synthetic` series is a
random walk for demos and says nothing about markets.
