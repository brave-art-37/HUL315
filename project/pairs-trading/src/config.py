"""Project-wide defaults for the banking-universe command-line pipeline.
The interactive dashboard's run-specific settings are captured in each run.
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "results"

# Configured NIFTY Bank constituent snapshot. The index rebalances periodically;
# check the official NIFTY Bank page before presenting the universe as current.
TICKERS = [
    "HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS",
    "FEDERALBNK.NS", "INDUSINDBK.NS", "AUBANK.NS", "IDFCFIRSTB.NS", "BANKBARODA.NS",
    "CANBK.NS", "PNB.NS", "UNIONBANK.NS", "YESBANK.NS",
]
BENCHMARK_TICKERS = ["^NSEI", "^BSESN", "^NSEBANK"]
BENCHMARK_TICKER = "^NSEI"
START_DATE = "2019-01-01"
END_DATE = "2026-10-18"  # end date is exclusive in yfinance
PRICE_FIELD = "Close"  # auto_adjust=True: Close is adjusted for corporate actions
TRAIN_RATIO = 0.72
CORRELATION_THRESHOLD = 0.80
ADF_PVALUE_THRESHOLD = 0.05
MAX_SELECTED_PAIRS = 5
ADF_REGRESSION = "c"
ADF_AUTOLAG = "AIC"
ENTRY_Z = 2.0
EXIT_Z = 0.5
STOP_Z = 3.5
TRANSACTION_COST_BPS = 5.0
SLIPPAGE_BPS = 5.0
INITIAL_CAPITAL = 1_000_000.0
TRADING_DAYS_PER_YEAR = 252
RANDOM_SEED = 42
USE_SYNTHETIC_IF_DOWNLOAD_FAILS = False
SYNTHETIC_N_DAYS = 1500
