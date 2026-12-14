"""Load prices into PostgreSQL.

    python -m backtester.load synthetic SYNTH
    python -m backtester.load csv AAPL path/to/aapl.csv
    python -m backtester.load yahoo SPY QQQ        # needs: pip install yfinance
"""
import sys

from . import data, db


def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0] not in {"synthetic", "csv", "yahoo"}:
        raise SystemExit(__doc__)
    db.init()
    kind = argv[0]
    if kind == "synthetic":
        print(argv[1], db.save_prices(argv[1].upper(), data.synthetic(), "synthetic"), "bars")
    elif kind == "csv":
        print(argv[1], db.save_prices(argv[1].upper(), data.from_csv(argv[2]), "csv"), "bars")
    else:
        for symbol in argv[1:]:
            print(symbol, db.save_prices(symbol.upper(), data.from_yahoo(symbol), "yahoo"), "bars")


if __name__ == "__main__":
    main(sys.argv[1:])
