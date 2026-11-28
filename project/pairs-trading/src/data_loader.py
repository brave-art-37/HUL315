"""
data_loader.py
===============
Downloads, validates, cleans, and caches daily NSE equity price data.

Design:
- Tries a real download via yfinance first.
- If the download fails (network restriction, rate limit, bad ticker,
  no internet), it does NOT silently invent "real" numbers. It raises
  a clear, logged error and -- only if the caller explicitly allows it
  via config.USE_SYNTHETIC_IF_DOWNLOAD_FAILS -- falls back to a
  clearly-labeled SYNTHETIC dataset built from a mean-reverting
  cointegrated process, generated purely so the rest of the pipeline
  (regression, ADF, signals, backtest, plots) can be exercised
  end-to-end.
- Every synthetic file and every plot/report built from synthetic data
  is tagged with "SYNTHETIC" in its filename / header so it can never
  be mistaken for a live-market result.

Re-running this script is idempotent: if cleaned CSVs already exist in
data/raw, it will reuse them unless force_refresh=True.
"""

from __future__ import annotations

import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config

logging.basicConfig(
    level=logging.INFO,
    format="[data_loader] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


class DataDownloadError(RuntimeError):
    """Raised when a real market-data download fails."""


# ----------------------------------------------------------------------
# Real data download
# ----------------------------------------------------------------------
def _download_real_data(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Attempts a real yfinance download for `tickers`.
    Returns a wide DataFrame of adjusted close prices (columns = tickers).
    Raises DataDownloadError if it cannot get usable data for at least
    two tickers (the minimum needed to form one pair).
    """
    import yfinance as yf

    logger.info(f"Attempting live download for {len(tickers)} tickers "
                f"from {start} to {end} ...")

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    if raw is None or raw.empty:
        raise DataDownloadError(
            "yfinance returned an empty result for the full ticker list. "
            "This environment's network egress may be blocking "
            "query1.finance.yahoo.com / query2.finance.yahoo.com. "
            "Re-run this script on a machine with normal internet access."
        )

    prices = {}
    failed = []
    for t in tickers:
        try:
            col = raw[t][config.PRICE_FIELD] if len(tickers) > 1 else raw[config.PRICE_FIELD]
            col = col.dropna()
            if len(col) < 50:
                failed.append(t)
                continue
            prices[t] = col
        except Exception:
            failed.append(t)

    if failed:
        logger.warning(f"Tickers with unusable/missing data, dropped: {failed}")

    if len(prices) < 2:
        raise DataDownloadError(
            f"Only {len(prices)} ticker(s) returned usable data; need at "
            f"least 2 to form a pair. Failed: {failed}"
        )

    df = pd.DataFrame(prices)
    df.index.name = "Date"
    return df


# ----------------------------------------------------------------------
# Synthetic fallback data (clearly labeled, never presented as real)
# ----------------------------------------------------------------------
def _generate_synthetic_data(tickers: list[str], n_days: int) -> pd.DataFrame:
    """
    Builds a SYNTHETIC price panel for pipeline testing only.

    Construction: for each consecutive pair of tickers in the list we
    force a genuinely cointegrated relationship (shared stochastic
    trend + a stationary AR(1) spread with negative feedback), and the
    remaining tickers are independent GBM-like random walks. This gives
    the pair-screening step some pairs that SHOULD be found stationary
    and many that should correctly be rejected -- which is what you'd
    want when testing that the screening logic actually works.

    THIS IS NOT MARKET DATA. It exists only because live NSE data could
    not be reached from this execution environment.
    """
    rng = np.random.default_rng(config.RANDOM_SEED)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)

    data = {}
    n = len(tickers)
    i = 0
    while i < n:
        if i + 1 < n and i // 2 < 3:
            # Build a cointegrated pair for the first 3 consecutive pairs
            common_trend = np.cumsum(rng.normal(0.0003, 0.012, n_days))
            log_a = 4.5 + common_trend + rng.normal(0, 0.01, n_days)

            beta_true = rng.uniform(0.7, 1.3)
            spread = np.zeros(n_days)
            phi = rng.uniform(0.90, 0.96)  # AR(1) coefficient -> stationary, has a half-life
            spread_sigma = rng.uniform(0.02, 0.05)
            for t in range(1, n_days):
                spread[t] = phi * spread[t - 1] + rng.normal(0, spread_sigma)

            log_b = (log_a - spread) / beta_true

            data[tickers[i]] = np.exp(log_a) * 100
            data[tickers[i + 1]] = np.exp(log_b) * 100
            i += 2
        else:
            walk = np.cumsum(rng.normal(0.0002, 0.015, n_days))
            data[tickers[i]] = np.exp(4.5 + walk) * 100
            i += 1

    df = pd.DataFrame(data, index=dates)
    df.index.name = "Date"
    return df


# ----------------------------------------------------------------------
# Data quality checks
# ----------------------------------------------------------------------
def run_data_quality_checks(df: pd.DataFrame, label: str) -> dict:
    """
    Checks missing values, duplicate timestamps, non-positive prices,
    and observation gaps. Returns a summary dict and writes a report.
    """
    report_lines = [f"DATA QUALITY REPORT ({label})", "=" * 50]

    n_missing = int(df.isna().sum().sum())
    report_lines.append(f"Total missing cells: {n_missing}")

    n_dupes = int(df.index.duplicated().sum())
    report_lines.append(f"Duplicate timestamps: {n_dupes}")

    non_positive = int((df <= 0).sum().sum())
    report_lines.append(f"Non-positive price observations: {non_positive}")

    date_range = f"{df.index.min().date()} to {df.index.max().date()}"
    report_lines.append(f"Date range: {date_range}")
    report_lines.append(f"Number of trading days: {len(df)}")
    report_lines.append(f"Tickers: {list(df.columns)}")

    per_ticker_missing = df.isna().sum()
    for t, m in per_ticker_missing.items():
        report_lines.append(f"  {t}: {m} missing observations "
                             f"({m / len(df):.2%})")

    summary = {
        "n_missing": n_missing,
        "n_dupes": n_dupes,
        "non_positive": non_positive,
        "date_range": date_range,
        "n_days": len(df),
    }

    report_text = "\n".join(report_lines)
    logger.info("\n" + report_text)

    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.DATA_PROCESSED_DIR / f"data_quality_report_{label}.txt"
    out_path.write_text(report_text)

    return summary


def clean_and_align(df: pd.DataFrame) -> pd.DataFrame:
    """
    - sorts by date
    - drops duplicate timestamps (keep first)
    - forward-fills small gaps (<=2 consecutive days), does NOT
      fabricate long gaps
    - drops any ticker column that still has >5% missing after that
    - drops any remaining rows with NaNs (keeps a fully aligned panel)
    """
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]

    df = df.ffill(limit=2)

    missing_frac = df.isna().mean()
    bad_cols = missing_frac[missing_frac > 0.05].index.tolist()
    if bad_cols:
        logger.warning(f"Dropping tickers with >5% missing after ffill(2): {bad_cols}")
        df = df.drop(columns=bad_cols)

    before = len(df)
    df = df.dropna(how="any")
    after = len(df)
    if before != after:
        logger.info(f"Dropped {before - after} rows still containing NaNs "
                     f"after alignment (common-date intersection).")

    df = df[(df > 0).all(axis=1)]  # drop any residual non-positive rows

    return df


# ----------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------
def load_price_panel(force_refresh: bool = False) -> tuple[pd.DataFrame, bool]:
    """
    Returns (price_df, is_synthetic).

    price_df: wide DataFrame, index=Date, columns=tickers, values=adjusted close.
    is_synthetic: True if real download failed and synthetic fallback was used.
    """
    config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    real_cache = config.DATA_RAW_DIR / "prices_real.csv"
    synth_cache = config.DATA_RAW_DIR / "prices_SYNTHETIC.csv"

    if not force_refresh and real_cache.exists():
        logger.info(f"Loading cached REAL data from {real_cache}")
        df = pd.read_csv(real_cache, index_col="Date", parse_dates=True)
        return df, False

    # Synthetic data are used only when the user explicitly enables the
    # fallback. In real-data mode, never load a leftover synthetic cache.
    if (not force_refresh and synth_cache.exists()
            and config.USE_SYNTHETIC_IF_DOWNLOAD_FAILS):
        logger.info(f"Loading cached SYNTHETIC data from {synth_cache}")
        df = pd.read_csv(synth_cache, index_col="Date", parse_dates=True)
        return df, True

    is_synthetic = False
    try:
        df = _download_real_data(config.TICKERS, config.START_DATE, config.END_DATE)
        df.to_csv(real_cache)
        logger.info(f"Saved real data to {real_cache}")
    except DataDownloadError as e:
        logger.error(f"REAL DATA DOWNLOAD FAILED: {e}")
        if not config.USE_SYNTHETIC_IF_DOWNLOAD_FAILS:
            raise
        logger.warning(
            "Falling back to a SYNTHETIC dataset for pipeline testing only. "
            "This is NOT market data and must never be reported as a real result."
        )
        df = _generate_synthetic_data(config.TICKERS, config.SYNTHETIC_N_DAYS)
        df.to_csv(synth_cache)
        logger.info(f"Saved synthetic data to {synth_cache}")
        is_synthetic = True

    return df, is_synthetic


if __name__ == "__main__":
    prices, synthetic = load_price_panel(force_refresh=True)
    label = "SYNTHETIC" if synthetic else "real"
    run_data_quality_checks(prices, label)
    cleaned = clean_and_align(prices)
    out_path = config.DATA_PROCESSED_DIR / f"prices_clean_{label}.csv"
    cleaned.to_csv(out_path)
    print(f"Saved cleaned panel ({label}) to {out_path}, shape={cleaned.shape}")
