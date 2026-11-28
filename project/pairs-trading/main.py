"""
main.py
=======
Runs the complete Version 1 pipeline end-to-end:

  1.  Load / download data
  2.  Clean data
  3.  Chronological train/test split
  4.  Generate candidate pairs
  5.  Correlation pre-filter (train only)
  6.  OLS estimation (train only)
  7.  ADF testing (train only)
  8.  Select final pairs (transparent rule)
  9.  Freeze training parameters (beta, mu, sigma)
  10. Generate TEST-set signals (no re-estimation)
  11. Backtest (with and without costs)
  12. Calculate performance metrics
  13. Generate plots
  14. Save CSV results
  15. Print final summary

Run with:  python main.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

from src import config
from src.data_loader import load_price_panel, run_data_quality_checks, clean_and_align
from src.preprocessing import train_test_split_chronological, to_log_prices
from src.pair_selection import generate_candidate_pairs, correlation_prefilter, screen_pairs, select_final_pairs
from src.regression import estimate_hedge_ratio, compute_spread
from src.stationarity import run_adf_test, estimate_half_life
from src.signals import freeze_pair_params, compute_zscore_series, generate_positions
from src.backtest import run_backtest
from src.performance import compute_performance_metrics, trades_to_dataframe
from src import visualization as viz

warnings.filterwarnings("ignore")


def main():
    print("=" * 70)
    print("STATISTICAL ARBITRAGE PAIRS TRADING — VERSION 1 PIPELINE")
    print("=" * 70)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------
    # 1-2. Load + clean data
    # ---------------------------------------------------------------
    print("\n[1/15] Loading data...")
    prices_raw, is_synthetic = load_price_panel()
    label = "SYNTHETIC" if is_synthetic else "real"
    if is_synthetic:
        print("  *** WARNING: live NSE data could not be downloaded from this "
              "environment. Using a SYNTHETIC dataset for pipeline testing. ***")
        print("  *** Every figure/result below is tagged SYNTHETIC. Re-run on "
              "a machine with normal internet access for real results. ***")

    print("\n[2/15] Cleaning and aligning data...")
    quality_summary = run_data_quality_checks(prices_raw, label)
    prices = clean_and_align(prices_raw)
    prices.to_csv(config.DATA_PROCESSED_DIR / f"prices_clean_{label}.csv")
    print(f"  Clean panel shape: {prices.shape}, "
          f"{prices.index.min().date()} to {prices.index.max().date()}")

    # ---------------------------------------------------------------
    # 3. Train/test split (chronological, on actual available dates)
    # ---------------------------------------------------------------
    print("\n[3/15] Splitting train/test (chronological)...")
    train_prices, test_prices = train_test_split_chronological(prices, config.TRAIN_RATIO)
    print(f"  Train: {train_prices.index.min().date()} to {train_prices.index.max().date()} "
          f"({len(train_prices)} obs)")
    print(f"  Test:  {test_prices.index.min().date()} to {test_prices.index.max().date()} "
          f"({len(test_prices)} obs)")

    train_log = to_log_prices(train_prices)
    test_log = to_log_prices(test_prices)
    full_log = to_log_prices(prices)

    # ---------------------------------------------------------------
    # 4-7. Candidate pairs -> correlation filter -> OLS + ADF (TRAIN ONLY)
    # ---------------------------------------------------------------
    print("\n[4/15] Generating candidate pairs...")
    all_pairs = generate_candidate_pairs(list(prices.columns))
    print(f"  {len(prices.columns)} tickers -> {len(all_pairs)} candidate pairs")

    print(f"\n[5/15] Correlation pre-filter (threshold={config.CORRELATION_THRESHOLD}, TRAIN only)...")
    corr_survivors = correlation_prefilter(train_prices, all_pairs, config.CORRELATION_THRESHOLD)
    print(f"  {len(corr_survivors)} pairs passed correlation pre-filter")

    print("\n[6-7/15] OLS hedge-ratio estimation + ADF stationarity test (TRAIN only)...")
    screening_table = screen_pairs(train_log, corr_survivors, config.ADF_PVALUE_THRESHOLD)
    screening_table.to_csv(config.RESULTS_DIR / "pair_statistics.csv", index=False)
    n_stationary = int(screening_table["stationary"].sum())
    print(f"  {n_stationary} / {len(screening_table)} correlation-surviving pairs "
          f"show stationary spreads (ADF p < {config.ADF_PVALUE_THRESHOLD})")

    # ---------------------------------------------------------------
    # 8. Select final pairs (transparent rule)
    # ---------------------------------------------------------------
    print(f"\n[8/15] Selecting up to {config.MAX_SELECTED_PAIRS} pairs "
          f"(stationary==True, ranked by ascending ADF p-value)...")
    final_pairs = select_final_pairs(screening_table, config.MAX_SELECTED_PAIRS)

    if len(final_pairs) == 0:
        print("\n  No pairs passed both the correlation and stationarity screens.")
        print("  This is a legitimate outcome, not a bug -- it means the "
              "universe/threshold combination did not produce a tradeable "
              "pair on this data. Try loosening CORRELATION_THRESHOLD or "
              "ADF_PVALUE_THRESHOLD in config.py, or expanding the universe.")
        _save_empty_summary()
        return

    print(f"  Selected {len(final_pairs)} pair(s):")
    for _, row in final_pairs.iterrows():
        print(f"    {row['pair']}: corr={row['correlation']:.3f}, beta={row['beta']:.3f}, "
              f"ADF p={row['adf_pvalue']:.4f}, half-life={row['half_life_days']}")

    # correlation heatmap (uses all tickers, train data)
    viz.plot_correlation_heatmap(train_prices, is_synthetic)

    # ---------------------------------------------------------------
    # 9-13. For each selected pair: freeze params, signal on TEST, backtest, plot
    # ---------------------------------------------------------------
    all_trade_logs = []
    all_summaries = []

    for rank, (_, pair_row) in enumerate(final_pairs.iterrows(), start=1):
        a, b = pair_row["stock_a"], pair_row["stock_b"]
        pair_label = f"{a}-{b}"
        print(f"\n[9-13/15] Processing pair {rank}/{len(final_pairs)}: {pair_label}")

        params = freeze_pair_params(pair_row)
        print(f"  Frozen (train-only) params -> beta={params.beta:.4f}, "
              f"mu={params.mu:.5f}, sigma={params.sigma:.5f}")

        # Signals generated on the FULL log-price series using frozen
        # params (test region is what's backtested; a short train tail
        # is kept only so plots show continuity, never for re-fitting).
        signal_full = compute_zscore_series(full_log, params)
        signal_test = signal_full.loc[test_log.index]

        positions_test = generate_positions(
            signal_test["z"], config.ENTRY_Z, config.EXIT_Z, config.STOP_Z
        )

        price_a_test = test_prices[a]
        price_b_test = test_prices[b]

        daily_with_costs, trades_with_costs = run_backtest(
            signal_test, positions_test, pair_label, params.beta,
            price_a_test, price_b_test, apply_costs=True,
        )
        daily_no_costs, trades_no_costs = run_backtest(
            signal_test, positions_test, pair_label, params.beta,
            price_a_test, price_b_test, apply_costs=False,
        )

        metrics_with_costs = compute_performance_metrics(daily_with_costs, trades_with_costs)
        metrics_no_costs = compute_performance_metrics(daily_no_costs, trades_no_costs)

        print(f"  [WITH costs] trades={metrics_with_costs['n_trades']}, "
              f"total_return={metrics_with_costs['total_return']:.2%}, "
              f"sharpe={metrics_with_costs['sharpe_ratio']:.2f}, "
              f"max_dd={metrics_with_costs['max_drawdown']:.2%}")
        print(f"  [NO costs]   trades={metrics_no_costs['n_trades']}, "
              f"total_return={metrics_no_costs['total_return']:.2%}, "
              f"sharpe={metrics_no_costs['sharpe_ratio']:.2f}, "
              f"max_dd={metrics_no_costs['max_drawdown']:.2%}")

        trade_df = trades_to_dataframe(trades_with_costs)
        trade_df["pair"] = pair_label
        all_trade_logs.append(trade_df)

        all_summaries.append({
            "pair": pair_label,
            "n_trades": metrics_with_costs["n_trades"],
            "total_return": metrics_with_costs["total_return"],
            "annualized_return": metrics_with_costs["annualized_return"],
            "volatility": metrics_with_costs["annualized_volatility"],
            "sharpe": metrics_with_costs["sharpe_ratio"],
            "max_drawdown": metrics_with_costs["max_drawdown"],
            "win_rate": metrics_with_costs["win_rate"],
            "avg_holding_days": metrics_with_costs["avg_holding_days"],
            "profit_factor": metrics_with_costs["profit_factor"],
            "return_after_costs": metrics_with_costs["total_return"],
            "return_before_costs": metrics_no_costs["total_return"],
        })

        # ---- plots for this pair ----
        suffix = f"_{a.replace('.', '')}_{b.replace('.', '')}"
        viz.plot_price_series(test_prices[a], test_prices[b], a, b, is_synthetic, suffix)

        hedge = estimate_hedge_ratio(train_log[a], train_log[b], (a, b))
        viz.plot_ols_relationship(train_log[a], train_log[b], hedge.alpha, hedge.beta, a, b, is_synthetic, suffix)
        viz.plot_residual_diagnostics(hedge.residuals, a, b, is_synthetic, suffix)

        viz.plot_spread(signal_test["spread"], params.mu, a, b, is_synthetic, suffix)
        viz.plot_zscore(signal_test["z"], config.ENTRY_Z, config.EXIT_Z, config.STOP_Z, a, b, is_synthetic, suffix)
        viz.plot_entry_exit(signal_test["z"], positions_test, a, b, is_synthetic, suffix)
        viz.plot_equity_curve(daily_with_costs["equity"], daily_no_costs["equity"], a, b, is_synthetic, suffix)
        viz.plot_drawdown(daily_with_costs["drawdown"], a, b, is_synthetic, suffix)

        if len(trades_with_costs) > 0:
            viz.plot_trade_return_distribution(
                np.array([t.net_return for t in trades_with_costs]), a, b, is_synthetic, suffix
            )

    # ---------------------------------------------------------------
    # 14. Save CSV outputs
    # ---------------------------------------------------------------
    print("\n[14/15] Saving results...")
    viz.plot_screening_table(screening_table, is_synthetic)

    if all_trade_logs:
        full_trade_log = pd.concat(all_trade_logs, ignore_index=True)
    else:
        full_trade_log = pd.DataFrame()
    full_trade_log.to_csv(config.RESULTS_DIR / "trade_log.csv", index=False)

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(config.RESULTS_DIR / "backtest_summary.csv", index=False)

    label_file = config.RESULTS_DIR / "DATA_LABEL.txt"
    label_file.write_text(
        f"data_is_synthetic={is_synthetic}\n"
        f"{'THESE RESULTS USE SYNTHETIC DATA. NOT REAL MARKET RESULTS.' if is_synthetic else 'Results computed from live NSE data via yfinance.'}\n"
    )

    # ---------------------------------------------------------------
    # 15. Final summary
    # ---------------------------------------------------------------
    print("\n[15/15] DONE.")
    print("=" * 70)
    print("FINAL SUMMARY" + ("  [SYNTHETIC DATA — PIPELINE TEST, NOT A REAL RESULT]" if is_synthetic else ""))
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print(f"\nResults saved to: {config.RESULTS_DIR}")
    print(f"Figures saved to: {config.FIGURES_DIR}")


def _save_empty_summary():
    pd.DataFrame().to_csv(config.RESULTS_DIR / "backtest_summary.csv", index=False)
    pd.DataFrame().to_csv(config.RESULTS_DIR / "trade_log.csv", index=False)


if __name__ == "__main__":
    main()
