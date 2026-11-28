"""Core analytics for PairLab's interactive banking pairs-trading workbench.

All screening/model parameters are estimated from the formation (training)
period only. The test-period backtest uses daily adjusted closing prices and a
close-signal -> next close-to-close return convention. This is a research
simulation, not a brokerage execution simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any
import json
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


BANK_UNIVERSE: dict[str, str] = {
    # Configured constituent snapshot, ordered approximately by recent index weight.
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "AXISBANK.NS": "Axis Bank",
    "SBIN.NS": "State Bank of India",
    "FEDERALBNK.NS": "Federal Bank",
    "INDUSINDBK.NS": "IndusInd Bank",
    "AUBANK.NS": "AU Small Finance Bank",
    "IDFCFIRSTB.NS": "IDFC FIRST Bank",
    "BANKBARODA.NS": "Bank of Baroda",
    "CANBK.NS": "Canara Bank",
    "PNB.NS": "Punjab National Bank",
    "UNIONBANK.NS": "Union Bank of India",
    "YESBANK.NS": "Yes Bank",
}

BENCHMARKS: dict[str, str] = {
    "^NSEI": "NIFTY 50",
    "^BSESN": "BSE SENSEX",
    "^NSEBANK": "NIFTY BANK",
}


class DataDownloadError(RuntimeError):
    """Raised when real market data cannot be obtained or validated."""


def _normalise_index(index: pd.Index) -> pd.DatetimeIndex:
    result = pd.DatetimeIndex(pd.to_datetime(index))
    if result.tz is not None:
        result = result.tz_localize(None)
    return result.normalize()


def _extract_close(raw: pd.DataFrame, ticker: str) -> pd.Series | None:
    """Extract a Close column robustly across yfinance MultiIndex layouts."""
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        direct_candidates = [(ticker, "Close"), ("Close", ticker)]
        for candidate in direct_candidates:
            if candidate in raw.columns:
                series = raw.loc[:, candidate]
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                return pd.to_numeric(series, errors="coerce")
        # Fallback for changed MultiIndex ordering or field labels.
        for col in raw.columns:
            if ticker in tuple(map(str, col)) and any(str(x).lower() == "close" for x in col):
                series = raw.loc[:, col]
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                return pd.to_numeric(series, errors="coerce")
        # One-ticker downloads may still be a two-level MultiIndex.
        close_cols = [col for col in raw.columns if any(str(x).lower() == "close" for x in col)]
        if len(close_cols) == 1:
            series = raw.loc[:, close_cols[0]]
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]
            return pd.to_numeric(series, errors="coerce")
        return None
    if "Close" not in raw.columns:
        return None
    return pd.to_numeric(raw["Close"], errors="coerce")


def download_close_data(
    tickers: list[str], start_date: date | str, end_date: date | str
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Download auto-adjusted daily closes for selected stocks and benchmarks.

    The Yahoo/yfinance endpoint returns a bar structure; this function retains
    only the auto-adjusted Close field for analysis. `end_date` is inclusive in
    the UI, so the API end is shifted by one calendar day (exclusive endpoint).
    No synthetic fallback is ever used.
    """
    import yfinance as yf

    if isinstance(start_date, str):
        start_date = date.fromisoformat(start_date)
    if isinstance(end_date, str):
        end_date = date.fromisoformat(end_date)
    if start_date >= end_date:
        raise DataDownloadError("Start date must be earlier than end date.")

    tickers = list(dict.fromkeys(tickers))
    all_tickers = list(dict.fromkeys(tickers + list(BENCHMARKS.keys())))
    api_end = (end_date + timedelta(days=1)).isoformat()
    raw = yf.download(
        tickers=all_tickers,
        start=start_date.isoformat(),
        end=api_end,
        interval="1d",
        auto_adjust=True,
        actions=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    if raw is None or raw.empty:
        raise DataDownloadError(
            "Yahoo Finance returned no rows. Check internet access, date range, "
            "and yfinance installation; no synthetic data has been substituted."
        )

    close_series: dict[str, pd.Series] = {}
    status: dict[str, str] = {}
    for ticker in all_tickers:
        series = _extract_close(raw, ticker)
        if series is None:
            status[ticker] = "No Close column returned"
            continue
        series.index = _normalise_index(series.index)
        series = series[~series.index.duplicated(keep="last")].dropna().sort_index()
        series = series[(series.index.date >= start_date) & (series.index.date <= end_date)]
        if len(series) < 30:
            status[ticker] = f"Insufficient data ({len(series)} rows)"
            continue
        close_series[ticker] = series.astype(float)
        status[ticker] = f"OK ({len(series)} rows)"

    missing_stocks = [ticker for ticker in tickers if ticker not in close_series]
    if missing_stocks:
        detail = "; ".join(f"{ticker}: {status.get(ticker, 'download failed')}" for ticker in missing_stocks)
        raise DataDownloadError(
            "Could not obtain sufficient daily closing data for every selected stock: "
            + detail + ". Try a later start date or remove the ticker."
        )

    stock_df = pd.DataFrame({t: close_series[t] for t in tickers}).sort_index()
    stock_df.index.name = "Date"
    benchmark_cols = [t for t in BENCHMARKS if t in close_series]
    benchmark_df = pd.DataFrame({t: close_series[t] for t in benchmark_cols}).sort_index()
    benchmark_df.index.name = "Date"
    return stock_df, benchmark_df, status


def clean_stock_panel(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Align selected stocks on common dates without fabricating missing prices."""
    raw_rows = len(prices)
    prices = prices.copy()
    prices.index = _normalise_index(prices.index)
    prices = prices[~prices.index.duplicated(keep="last")].sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.where(prices > 0)
    missing_before = prices.isna().sum().to_dict()
    aligned = prices.dropna(how="any")
    summary = {
        "raw_rows": int(raw_rows),
        "aligned_rows": int(len(aligned)),
        "rows_removed_for_alignment": int(raw_rows - len(aligned)),
        "date_start": str(aligned.index.min().date()) if len(aligned) else None,
        "date_end": str(aligned.index.max().date()) if len(aligned) else None,
        "missing_by_ticker_before_alignment": {k: int(v) for k, v in missing_before.items()},
    }
    return aligned, summary


def chronological_split(prices: pd.DataFrame, train_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.55 <= train_fraction <= 0.90:
        raise ValueError("Training fraction must be between 0.55 and 0.90.")
    split_idx = int(np.floor(len(prices) * train_fraction))
    if split_idx < 50 or len(prices) - split_idx < 20:
        raise ValueError("Not enough aligned rows for a meaningful train/test split. Use a longer date range.")
    return prices.iloc[:split_idx].copy(), prices.iloc[split_idx:].copy()


def candidate_pair_analysis(train_prices: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pearson correlation of training-period daily log returns + all candidate pairs."""
    if len(train_prices.columns) < 2:
        raise ValueError("Select at least two stocks.")
    log_returns = np.log(train_prices).diff().dropna()
    corr_matrix = log_returns.corr(method="pearson")
    rows: list[dict[str, Any]] = []
    for a, b in combinations(list(train_prices.columns), 2):
        corr = float(corr_matrix.loc[a, b])
        rows.append({
            "Stock A": a,
            "Stock B": b,
            "Pair": f"{a.replace('.NS', '')} / {b.replace('.NS', '')}",
            "Pearson correlation": corr,
            "Absolute correlation": abs(corr),
            "Passes filter": bool(abs(corr) >= threshold),
            "Training observations": int(log_returns[[a, b]].dropna().shape[0]),
        })
    pairs = pd.DataFrame(rows).sort_values("Absolute correlation", ascending=False).reset_index(drop=True)
    return corr_matrix, pairs


def analyze_cointegration(
    train_prices: pd.DataFrame, stock_a: str, stock_b: str, significance: float = 0.05
) -> dict[str, Any]:
    """Engle-Granger test and same-sample OLS diagnostics on training log prices."""
    log_a = np.log(train_prices[stock_a]).dropna()
    log_b = np.log(train_prices[stock_b]).dropna()
    pair_data = pd.concat([log_a.rename("log_a"), log_b.rename("log_b")], axis=1).dropna()
    if len(pair_data) < 50:
        raise ValueError("At least 50 paired training observations are required for cointegration analysis.")
    log_a = pair_data["log_a"]
    log_b = pair_data["log_b"]
    coint_stat, coint_p, critical_values = coint(log_a, log_b, trend="c", method="aeg", autolag="aic")
    model = sm.OLS(log_a, sm.add_constant(log_b)).fit()
    alpha = float(model.params.iloc[0])
    beta = float(model.params.iloc[1])
    train_spread = pd.Series(model.resid, index=pair_data.index, name="spread")
    spread_mean = float(train_spread.mean())
    spread_std = float(train_spread.std(ddof=1))
    ci = model.conf_int(alpha=0.05)
    beta_ci = (float(ci.iloc[1, 0]), float(ci.iloc[1, 1]))

    # A simple AR(1)-style half-life diagnostic; not used as a model gate.
    spread_lag = train_spread.shift(1).dropna()
    spread_diff = train_spread.diff().dropna()
    aligned_lag = spread_lag.loc[spread_diff.index]
    hl_model = sm.OLS(spread_diff, sm.add_constant(aligned_lag)).fit()
    b = float(hl_model.params.iloc[1])
    half_life = float(-np.log(2) / b) if b < 0 else np.nan

    critical_map = {"1%": float(critical_values[0]), "5%": float(critical_values[1]), "10%": float(critical_values[2])}
    return {
        "stock_a": stock_a,
        "stock_b": stock_b,
        "pair_label": f"{stock_a.replace('.NS', '')} / {stock_b.replace('.NS', '')}",
        "n_obs": int(model.nobs),
        "coint_stat": float(coint_stat),
        "coint_pvalue": float(coint_p),
        "coint_critical_values": critical_map,
        "significance": float(significance),
        "passes_cointegration": bool(coint_p < significance),
        "alpha": alpha,
        "beta": beta,
        "beta_se": float(model.bse.iloc[1]),
        "beta_tstat": float(model.tvalues.iloc[1]),
        "beta_pvalue": float(model.pvalues.iloc[1]),
        "beta_ci_low": beta_ci[0],
        "beta_ci_high": beta_ci[1],
        "r_squared": float(model.rsquared),
        "ols_f_statistic": float(model.fvalue) if model.fvalue is not None else np.nan,
        "ols_f_pvalue": float(model.f_pvalue) if model.f_pvalue is not None else np.nan,
        "resid_std_error": float(np.sqrt(model.mse_resid)),
        "spread_mean": spread_mean,
        "spread_std": spread_std,
        "half_life_days": half_life,
        "train_spread": train_spread,
        "ols_model": model,
    }


def make_test_signal(test_prices: pd.DataFrame, analysis: dict[str, Any]) -> pd.DataFrame:
    """Create test spread/z-score with formation-period OLS and spread parameters frozen."""
    a, b = analysis["stock_a"], analysis["stock_b"]
    log_a = np.log(test_prices[a])
    log_b = np.log(test_prices[b])
    spread = log_a - analysis["alpha"] - analysis["beta"] * log_b
    sigma = analysis["spread_std"]
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Training spread standard deviation is zero or invalid; z-scores cannot be computed.")
    z = (spread - analysis["spread_mean"]) / sigma
    return pd.DataFrame({"log_a": log_a, "log_b": log_b, "spread": spread, "z": z}, index=test_prices.index)


def generate_positions(z: pd.Series, entry_z: float, exit_z: float, stop_z: float) -> pd.Series:
    """Close-time signal state machine. +1 long spread; -1 short spread; 0 flat."""
    if not (0 <= exit_z < entry_z < stop_z):
        raise ValueError("Require 0 <= exit threshold < entry threshold < stop threshold.")
    state = 0
    out: list[int] = []
    for value in z:
        if not np.isfinite(value):
            out.append(state)
            continue
        if state == 0:
            if value > entry_z:
                state = -1
            elif value < -entry_z:
                state = 1
        elif abs(value) < exit_z or abs(value) > stop_z:
            state = 0
        out.append(state)
    return pd.Series(out, index=z.index, name="target_position", dtype=int)


def backtest_pair(
    test_prices: pd.DataFrame,
    signal_df: pd.DataFrame,
    stock_a: str,
    stock_b: str,
    beta: float,
    entry_z: float,
    exit_z: float,
    stop_z: float,
    transaction_cost_bps: float,
    slippage_bps: float,
    initial_capital: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Out-of-sample backtest using adjusted closes and lagged target positions.

    Position signals are known after close t. Position[t-1] earns the return
    from close t-1 to close t, so today's closing signal cannot earn today's
    already-observed price move. Weights are a normalized beta-based spread
    proxy; this is an approximation, not a guarantee of market neutrality.
    """
    dates = signal_df.index
    prices = test_prices.loc[dates, [stock_a, stock_b]]
    positions = generate_positions(signal_df["z"], entry_z, exit_z, stop_z)

    # Signed normalized weights: long spread = long A, short beta-scaled B.
    gross_weight = 1.0 + abs(beta)
    weight_a = 1.0 / gross_weight
    weight_b = -float(beta) / gross_weight

    ret_a = prices[stock_a].pct_change().fillna(0.0)
    ret_b = prices[stock_b].pct_change().fillna(0.0)
    held_position = positions.shift(1).fillna(0.0)
    gross_daily = held_position * (weight_a * ret_a + weight_b * ret_b)

    turnover = positions.diff().abs()
    if len(turnover):
        turnover.iloc[0] = abs(float(positions.iloc[0]))
    cost_rate = (float(transaction_cost_bps) + float(slippage_bps)) / 10_000.0
    cost = turnover.fillna(0.0) * cost_rate
    net_daily = gross_daily - cost

    daily = pd.DataFrame({
        "price_a": prices[stock_a],
        "price_b": prices[stock_b],
        "spread": signal_df["spread"],
        "z_score": signal_df["z"],
        "target_position": positions,
        "position_earning_return": held_position,
        "return_a": ret_a,
        "return_b": ret_b,
        "gross_return": gross_daily,
        "transaction_cost_and_slippage": cost,
        "net_return": net_daily,
        "turnover_units": turnover.fillna(0.0),
    }, index=dates)
    daily["equity"] = float(initial_capital) * (1.0 + daily["net_return"]).cumprod()
    running_max = daily["equity"].cummax().clip(lower=float(initial_capital))
    daily["drawdown"] = daily["equity"] / running_max - 1.0
    daily["cum_net_return"] = daily["equity"] / float(initial_capital) - 1.0
    daily["cum_gross_return"] = (1.0 + daily["gross_return"]).cumprod() - 1.0

    trades = _make_trade_log(daily, positions, stock_a, stock_b, beta, transaction_cost_bps, slippage_bps)
    metrics = calculate_metrics(daily["net_return"], daily["equity"], daily["drawdown"], trades, initial_capital)
    metrics.update({"weight_a": weight_a, "weight_b": weight_b, "open_position_at_end": int(positions.iloc[-1]) if len(positions) else 0})
    return daily, trades, metrics


def _make_trade_log(
    daily: pd.DataFrame, positions: pd.Series, stock_a: str, stock_b: str, beta: float,
    transaction_cost_bps: float, slippage_bps: float
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    entry_i: int | None = None
    direction = 0
    for i, (dt, pos) in enumerate(positions.items()):
        prev = int(positions.iloc[i - 1]) if i > 0 else 0
        pos = int(pos)
        if entry_i is None and prev == 0 and pos != 0:
            entry_i, direction = i, pos
        elif entry_i is not None and pos == 0 and prev != 0:
            exit_i = i
            segment = daily.iloc[entry_i:exit_i + 1]
            gross = float((1.0 + segment["gross_return"]).prod() - 1.0)
            net = float((1.0 + segment["net_return"]).prod() - 1.0)
            cost_frac = float(segment["transaction_cost_and_slippage"].sum())
            rows.append({
                "pair": f"{stock_a.replace('.NS', '')} / {stock_b.replace('.NS', '')}",
                "status": "Closed",
                "direction": "LONG_SPREAD" if direction == 1 else "SHORT_SPREAD",
                "entry_date": positions.index[entry_i],
                "exit_date": positions.index[exit_i],
                "entry_z": float(positions_z_at(daily, entry_i)),
                "exit_z": float(daily["z_score"].iloc[exit_i]),
                "holding_sessions": int(exit_i - entry_i),
                "gross_return": gross,
                "transaction_cost_and_slippage": cost_frac,
                "net_return": net,
                "beta": float(beta),
            })
            entry_i = None
            direction = 0
    if entry_i is not None:
        segment = daily.iloc[entry_i:]
        rows.append({
            "pair": f"{stock_a.replace('.NS', '')} / {stock_b.replace('.NS', '')}",
            "status": "Open at test end",
            "direction": "LONG_SPREAD" if direction == 1 else "SHORT_SPREAD",
            "entry_date": positions.index[entry_i],
            "exit_date": pd.NaT,
            "entry_z": float(daily["z_score"].iloc[entry_i]),
            "exit_z": np.nan,
            "holding_sessions": int(len(positions) - 1 - entry_i),
            "gross_return": float((1.0 + segment["gross_return"]).prod() - 1.0),
            "transaction_cost_and_slippage": float(segment["transaction_cost_and_slippage"].sum()),
            "net_return": float((1.0 + segment["net_return"]).prod() - 1.0),
            "beta": float(beta),
        })
    return pd.DataFrame(rows)


def positions_z_at(daily: pd.DataFrame, idx: int) -> float:
    return float(daily["z_score"].iloc[idx])


def calculate_metrics(
    daily_returns: pd.Series, equity: pd.Series, drawdown: pd.Series, trades: pd.DataFrame, initial_capital: float
) -> dict[str, Any]:
    r = pd.to_numeric(daily_returns, errors="coerce").dropna()
    n = len(r)
    final_equity = float(equity.iloc[-1]) if len(equity) else float(initial_capital)
    total_return = final_equity / float(initial_capital) - 1.0
    annualized_return = (final_equity / float(initial_capital)) ** (252.0 / n) - 1.0 if n and final_equity > 0 else np.nan
    daily_std = float(r.std(ddof=1)) if n > 1 else np.nan
    annualized_vol = daily_std * np.sqrt(252.0) if np.isfinite(daily_std) else np.nan
    sharpe = float(r.mean() / daily_std * np.sqrt(252.0)) if np.isfinite(daily_std) and daily_std > 0 else np.nan
    max_drawdown = float(drawdown.min()) if len(drawdown) else np.nan

    closed = trades[trades.get("status", pd.Series(index=trades.index, dtype=object)) == "Closed"] if not trades.empty else trades
    trade_returns = pd.to_numeric(closed.get("net_return", pd.Series(dtype=float)), errors="coerce").dropna()
    wins = trade_returns[trade_returns > 0]
    losses = trade_returns[trade_returns < 0]
    gains_sum = float(wins.sum())
    loss_sum = float(-losses.sum())
    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return) if np.isfinite(annualized_return) else np.nan,
        "annualized_volatility": float(annualized_vol) if np.isfinite(annualized_vol) else np.nan,
        "sharpe_ratio": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "max_drawdown": max_drawdown,
        "n_closed_trades": int(len(closed)),
        "n_trades_including_open": int(len(trades)),
        "win_rate": float((trade_returns > 0).mean()) if len(trade_returns) else np.nan,
        "average_trade_return": float(trade_returns.mean()) if len(trade_returns) else np.nan,
        "average_holding_sessions": float(closed["holding_sessions"].mean()) if len(closed) else np.nan,
        "profit_factor": float(gains_sum / loss_sum) if loss_sum > 0 else (np.inf if gains_sum > 0 else np.nan),
        "final_equity": final_equity,
        "observations": int(n),
    }


def benchmark_comparison(
    benchmark_prices: pd.DataFrame, test_index: pd.DatetimeIndex, strategy_daily: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize out-of-sample net strategy and benchmark price-index curves to 100."""
    curves = pd.DataFrame(index=test_index)
    curves["PairLab strategy (net)"] = 100.0 * (1.0 + strategy_daily["net_return"].reindex(test_index).fillna(0.0)).cumprod()
    benchmark_returns: dict[str, pd.Series] = {}
    metrics_rows: list[dict[str, Any]] = []
    for ticker, label in BENCHMARKS.items():
        if ticker not in benchmark_prices.columns:
            continue
        px = benchmark_prices[ticker].reindex(test_index).dropna()
        if len(px) < 2:
            continue
        returns = px.pct_change().fillna(0.0)
        # First test-session benchmark return is set to zero to match strategy's no-position start.
        if len(returns):
            returns.iloc[0] = 0.0
        benchmark_returns[label] = returns.reindex(test_index).fillna(0.0)
        curves[label] = 100.0 * (1.0 + benchmark_returns[label]).cumprod()

    for label, series in [("PairLab strategy (net)", strategy_daily["net_return"].reindex(test_index).fillna(0.0)), *benchmark_returns.items()]:
        r = pd.to_numeric(series, errors="coerce").fillna(0.0)
        eq = (1.0 + r).cumprod()
        total = float(eq.iloc[-1] - 1.0) if len(eq) else np.nan
        ann = float(eq.iloc[-1] ** (252.0 / len(r)) - 1.0) if len(r) and eq.iloc[-1] > 0 else np.nan
        vol = float(r.std(ddof=1) * np.sqrt(252.0)) if len(r) > 1 else np.nan
        shp = float(r.mean() / r.std(ddof=1) * np.sqrt(252.0)) if len(r) > 1 and r.std(ddof=1) > 0 else np.nan
        dd = eq / eq.cummax().clip(lower=1.0) - 1.0
        metrics_rows.append({
            "Series": label,
            "Total return": total,
            "Annualized return": ann,
            "Annualized volatility": vol,
            "Sharpe (rf=0)": shp,
            "Max drawdown": float(dd.min()) if len(dd) else np.nan,
        })
    curves.index.name = "Date"
    return curves, pd.DataFrame(metrics_rows)


def save_run_outputs(
    root_dir: Path,
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
    analysis: dict[str, Any],
    daily: pd.DataFrame,
    trades: pd.DataFrame,
    comparison: pd.DataFrame,
    config_snapshot: dict[str, Any],
) -> Path:
    """Persist an auditable output bundle for one completed pair experiment."""
    from datetime import datetime

    pair_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", analysis["pair_label"]).strip("_")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{pair_slug}"
    out_dir = Path(root_dir) / "results" / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    stock_prices.to_csv(out_dir / "selected_stock_closes.csv")
    benchmark_prices.to_csv(out_dir / "benchmark_closes.csv")
    corr_matrix.to_csv(out_dir / "training_return_correlation.csv")
    candidate_pairs.to_csv(out_dir / "candidate_pairs.csv", index=False)
    daily.to_csv(out_dir / "out_of_sample_daily_backtest.csv")
    trades.to_csv(out_dir / "trade_log.csv", index=False)
    comparison.to_csv(out_dir / "performance_comparison.csv", index=False)

    json_safe = {k: v for k, v in analysis.items() if k not in {"train_spread", "ols_model"}}
    json_safe["train_spread_mean"] = analysis.get("spread_mean")
    json_safe["train_spread_std"] = analysis.get("spread_std")
    (out_dir / "pair_diagnostics.json").write_text(json.dumps(_json_safe(json_safe), indent=2))
    (out_dir / "experiment_config.json").write_text(json.dumps(_json_safe(config_snapshot), indent=2))
    (out_dir / "DATA_SOURCE.txt").write_text(
        "Prices downloaded from Yahoo Finance via yfinance; no synthetic data used.\n"
        "Stocks: auto-adjusted daily Close values. Index benchmarks use downloaded index Close values.\n"
        "This bundle is a research simulation; results depend on data availability and modeling assumptions.\n"
    )
    return out_dir


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
