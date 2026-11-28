"""Small Yahoo Finance smoke test. Run: python test_yfinance.py

This downloads a short history for 3 NSE tickers and saves nothing to the
main project's cache. An empty result means the connection/ticker needs
troubleshooting; it does not fabricate prices.
"""
from __future__ import annotations

import sys
import pandas as pd
import yfinance as yf

TICKERS = ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"]

print(f"Python: {sys.version.split()[0]}")
print(f"yfinance: {yf.__version__}")
print("Testing live Yahoo Finance download for:", ", ".join(TICKERS))

try:
    raw = yf.download(
        TICKERS,
        period="1mo",
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=False,
    )
except Exception as exc:
    print("DOWNLOAD FAILED:", repr(exc))
    raise SystemExit(1)

if raw is None or raw.empty:
    print("ERROR: Yahoo Finance returned no rows. Check connection, firewall, or try again later.")
    raise SystemExit(2)

close = {}
for ticker in TICKERS:
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker in raw.columns.get_level_values(0):
                series = raw[ticker]["Close"]
            elif ticker in raw.columns.get_level_values(-1):
                series = raw.xs(ticker, axis=1, level=-1)["Close"]
            else:
                print(f"WARNING: no columns returned for {ticker}")
                continue
        else:
            # Single-level output is possible in some yfinance versions.
            series = raw["Close"] if len(TICKERS) == 1 else None
            if series is None:
                raise KeyError("Unexpected single-level columns for multi-ticker download")
        series = series.dropna()
        if not series.empty:
            close[ticker] = series
            print(f"{ticker}: {len(series)} rows, latest close={series.iloc[-1]:.2f}, date={series.index[-1].date()}")
        else:
            print(f"WARNING: no usable Close data for {ticker}")
    except (KeyError, TypeError) as exc:
        print(f"WARNING: couldn't extract {ticker}: {exc}")

if len(close) < 2:
    print("ERROR: fewer than 2 tickers returned usable data; project cannot form pairs yet.")
    print("Returned columns:", raw.columns)
    raise SystemExit(3)

panel = pd.DataFrame(close).sort_index()
print("\nSMOKE TEST PASSED")
print("Panel shape:", panel.shape)
print(panel.tail())
