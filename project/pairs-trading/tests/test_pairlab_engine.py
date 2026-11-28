"""Unit tests use generated series only for testing the calculations; these are not market results."""
import numpy as np
import pandas as pd

from src.pairlab_engine import (
    clean_stock_panel,
    chronological_split,
    candidate_pair_analysis,
    analyze_cointegration,
    make_test_signal,
    generate_positions,
    backtest_pair,
    benchmark_comparison,
    _extract_close,
)


def cointegrated_test_prices(n=700, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n)
    log_b = 4.0 + np.cumsum(rng.normal(0.0003, 0.01, n))
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.78 * e[i - 1] + rng.normal(0, 0.018)
    log_a = 0.6 + 1.12 * log_b + e
    return pd.DataFrame({"A.NS": np.exp(log_a), "B.NS": np.exp(log_b)}, index=dates)


def test_clean_stock_panel_drops_rows_with_missing_prices_without_filling():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    df = pd.DataFrame({"A": [10, 11, np.nan, 13], "B": [20, 21, 22, 23]}, index=idx)
    cleaned, report = clean_stock_panel(df)
    assert len(cleaned) == 3
    assert report["rows_removed_for_alignment"] == 1
    assert cleaned.isna().sum().sum() == 0


def test_chronological_split_preserves_time_order():
    prices = cointegrated_test_prices(200)
    train, test = chronological_split(prices, 0.75)
    assert train.index.max() < test.index.min()
    assert len(train) == 150
    assert len(test) == 50


def test_pair_table_uses_returns_and_has_all_pairs():
    prices = cointegrated_test_prices(250)
    corr, pairs = candidate_pair_analysis(prices, threshold=0.3)
    assert corr.shape == (2, 2)
    assert len(pairs) == 1
    assert "Pearson correlation" in pairs.columns
    assert "Passes filter" in pairs.columns


def test_engle_granger_and_ols_produce_train_only_diagnostics():
    prices = cointegrated_test_prices()
    train, _ = chronological_split(prices, 0.72)
    result = analyze_cointegration(train, "A.NS", "B.NS", significance=0.05)
    assert np.isfinite(result["beta"])
    assert np.isfinite(result["coint_pvalue"])
    assert result["spread_std"] > 0
    assert len(result["train_spread"]) == len(train)


def test_signal_state_machine_entry_exit_stop():
    z = pd.Series([0, 2.1, 2.4, 0.3, -2.1, -3.6, -0.1])
    positions = generate_positions(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    assert positions.tolist() == [0, -1, -1, 0, 1, 0, 0]


def test_backtest_uses_lagged_position_and_applies_costs():
    prices = cointegrated_test_prices()
    train, test = chronological_split(prices, 0.72)
    result = analyze_cointegration(train, "A.NS", "B.NS", significance=0.05)
    signal = make_test_signal(test, result)
    signal["z"] = 0.0
    signal.loc[signal.index[2], "z"] = -2.5
    signal.loc[signal.index[3], "z"] = -2.7
    signal.loc[signal.index[5], "z"] = 0.0
    daily, trades, metrics = backtest_pair(
        test_prices=test,
        signal_df=signal,
        stock_a="A.NS",
        stock_b="B.NS",
        beta=result["beta"],
        entry_z=2.0,
        exit_z=0.5,
        stop_z=3.5,
        transaction_cost_bps=5,
        slippage_bps=5,
        initial_capital=1_000_000,
    )
    # Position activated at close of index[2] must not earn index[2]'s return.
    assert daily["position_earning_return"].iloc[2] == 0
    assert daily["target_position"].iloc[2] == 1
    assert daily["position_earning_return"].iloc[3] == 1
    assert (daily["transaction_cost_and_slippage"] >= 0).all()
    assert metrics["observations"] == len(test)
    assert not trades.empty


def test_benchmark_comparison_builds_normalized_curves():
    prices = cointegrated_test_prices()
    train, test = chronological_split(prices, 0.72)
    result = analyze_cointegration(train, "A.NS", "B.NS", significance=0.05)
    signals = make_test_signal(test, result)
    daily, _, _ = backtest_pair(test, signals, "A.NS", "B.NS", result["beta"], 2.0, 0.5, 3.5, 5, 5, 1_000_000)
    benchmarks = pd.DataFrame({"^NSEI": test["A.NS"], "^BSESN": test["B.NS"], "^NSEBANK": test["A.NS"]}, index=test.index)
    curves, comparison = benchmark_comparison(benchmarks, test.index, daily)
    assert "PairLab strategy (net)" in curves.columns
    assert "NIFTY 50" in curves.columns
    assert len(comparison) == 4


def test_extract_close_handles_both_yfinance_multiindex_layouts():
    idx = pd.date_range("2025-01-01", periods=3, freq="D")
    ticker_first = pd.DataFrame(
        [[10, 100, 20, 200], [11, 101, 21, 201], [12, 102, 22, 202]],
        index=idx,
        columns=pd.MultiIndex.from_tuples([
            ("A.NS", "Close"), ("A.NS", "Open"), ("B.NS", "Close"), ("B.NS", "Open")
        ]),
    )
    assert _extract_close(ticker_first, "A.NS").tolist() == [10, 11, 12]
    price_first = ticker_first.copy()
    price_first.columns = pd.MultiIndex.from_tuples([(field, ticker) for ticker, field in ticker_first.columns])
    assert _extract_close(price_first, "B.NS").tolist() == [20, 21, 22]
