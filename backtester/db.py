from __future__ import annotations

import os

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol text NOT NULL,
    date   date NOT NULL,
    open   double precision NOT NULL CHECK (open > 0),
    high   double precision NOT NULL CHECK (high > 0),
    low    double precision NOT NULL CHECK (low > 0),
    close  double precision NOT NULL CHECK (close > 0),
    volume double precision NOT NULL,
    source text NOT NULL,
    PRIMARY KEY (symbol, date)
);
CREATE TABLE IF NOT EXISTS runs (
    id         bigserial PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    symbol     text NOT NULL,
    kind       text NOT NULL,
    request    jsonb NOT NULL,
    metrics    jsonb NOT NULL
);
"""


def connect() -> psycopg.Connection:
    return psycopg.connect(os.environ.get("DATABASE_URL", "dbname=quant_backtester"))


def init() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)


def save_prices(symbol: str, frame: pd.DataFrame, source: str) -> int:
    """Replace a symbol's history, so two sources are never mixed in one series."""
    rows = [(symbol, d.date(), *map(float, r), source) for d, r in zip(frame.index, frame.to_numpy())]
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM prices WHERE symbol = %s", (symbol,))
        cur.executemany("INSERT INTO prices VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", rows)
    return len(rows)


def load_prices(symbol: str, start=None, end=None) -> pd.DataFrame:
    with connect() as conn:
        rows = conn.execute(
            "SELECT date, open, high, low, close, volume FROM prices WHERE symbol = %s "
            "AND (%s::date IS NULL OR date >= %s) AND (%s::date IS NULL OR date <= %s) ORDER BY date",
            (symbol, start, start, end, end),
        ).fetchall()
    frame = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    return frame.set_index(pd.DatetimeIndex(frame.pop("date")))


def symbols() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT symbol, min(date), max(date), count(*), min(source) FROM prices GROUP BY symbol ORDER BY symbol"
        ).fetchall()
    return [{"symbol": s, "start": str(a), "end": str(b), "bars": n, "source": src} for s, a, b, n, src in rows]


def save_run(symbol: str, kind: str, request: dict, metrics: dict) -> int:
    with connect() as conn:
        return conn.execute(
            "INSERT INTO runs (symbol, kind, request, metrics) VALUES (%s,%s,%s,%s) RETURNING id",
            (symbol, kind, Jsonb(request), Jsonb(metrics)),
        ).fetchone()[0]
