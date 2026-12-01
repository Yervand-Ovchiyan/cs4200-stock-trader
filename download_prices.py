"""
download_prices.py

Downloads real daily prices from Yahoo Finance (through the yfinance
library) and writes them in the format app.py reads:

    date, ticker, close, volume

    python download_prices.py                       # defaults below
    python download_prices.py sample_prices.csv 2019-01-01 2025-12-31

Needs: pip install yfinance

Prices are split and dividend adjusted (auto_adjust=True). Without
that, a stock split looks like a 90 percent crash overnight and the
model learns nonsense from it.

Then build the matching news file with:
    python make_headlines.py sample_prices.csv headlines.csv
"""

import sys

import pandas as pd

try:
    import yfinance as yf
except ModuleNotFoundError:
    print("yfinance is not installed. Run:  pip install yfinance")
    sys.exit(1)


# 20 large, long-listed US stocks from different sectors, so the picks
# are not all one industry moving together.
TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",   # tech
    "JPM", "BAC", "V",                          # finance
    "JNJ", "PFE", "UNH",                        # health
    "XOM", "CVX",                               # energy
    "KO", "PG", "WMT", "MCD",                   # consumer
    "CAT", "BA", "DIS",                         # industrial / media
]

DEFAULT_OUT = "sample_prices.csv"
DEFAULT_START = "2019-01-01"
DEFAULT_END = "2025-12-31"


def download(tickers, start, end):
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column", threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo returned no data. Check the internet "
                           "connection and the ticker symbols.")

    # wide (one column per ticker) -> long (one row per ticker per day)
    close = raw["Close"].stack().rename("close")
    volume = raw["Volume"].stack().rename("volume")
    df = pd.concat([close, volume], axis=1).reset_index()
    df.columns = ["date", "ticker", "close", "volume"]

    df = df.dropna(subset=["close"])
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["close"] = df["close"].round(4)
    df["volume"] = df["volume"].fillna(0).astype("int64")
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    start = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_START
    end = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_END

    print(f"Downloading {len(TICKERS)} tickers, {start} to {end}...")
    df = download(TICKERS, start, end)

    missing = sorted(set(TICKERS) - set(df["ticker"]))
    if missing:
        print("  no data for: " + ", ".join(missing))

    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df):,} rows, {df['ticker'].nunique()} stocks, "
          f"{df['date'].min()} to {df['date'].max()}")
    print(f"Next:  python make_headlines.py {out} headlines.csv")


if __name__ == "__main__":
    main()
