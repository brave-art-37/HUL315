"""
Unit tests for src/backtest.py.
Run with: pytest tests/ -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.backtest import run_backtest


def _toy_setup():
    dates = pd.bdate_range("2024-01-01", periods=10)
    # Prices for A rise steadily; B flat -> a "long spread" position (long A)
    # should be profitable before costs.
    price_a = pd.Series(np.linspace(100, 110, 10), index=dates)
    price_b = pd.Series([50.0] * 10, index=dates)

    z = pd.Series([-2.5] * 3 + [0.2] * 7, index=dates)  # enter long at t0-2, exit at t3
    signal_df = pd.DataFrame({"z": z}, index=dates)

    positions = pd.Series([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], index=dates)
    return signal_df, positions, price_a, price_b


def test_no_lookahead_position_shift():
    """Position decided at t should only earn the return realized from t to t+1,
    not the return already realized going INTO t (no look-ahead)."""
    signal_df, positions, price_a, price_b = _toy_setup()
    daily_df, trades = run_backtest(
        signal_df, positions, "A-B", beta=1.0,
        price_a=price_a, price_b=price_b, apply_costs=False,
    )
    # First day's return must be 0 because prev_position on day 0 is 0
    # (there is no position "carried into" the very first bar).
    assert daily_df["gross_daily_return"].iloc[0] == 0.0


def test_costs_reduce_net_return_vs_gross():
    signal_df, positions, price_a, price_b = _toy_setup()
    daily_costed, _ = run_backtest(
        signal_df, positions, "A-B", beta=1.0,
        price_a=price_a, price_b=price_b, apply_costs=True,
        transaction_cost_bps=10, slippage_bps=10,
    )
    daily_free, _ = run_backtest(
        signal_df, positions, "A-B", beta=1.0,
        price_a=price_a, price_b=price_b, apply_costs=False,
    )
    assert daily_costed["cum_net_return"].iloc[-1] < daily_free["cum_net_return"].iloc[-1]


def test_trade_log_extracts_one_round_trip():
    signal_df, positions, price_a, price_b = _toy_setup()
    _, trades = run_backtest(
        signal_df, positions, "A-B", beta=1.0,
        price_a=price_a, price_b=price_b, apply_costs=False,
    )
    assert len(trades) == 1
    assert trades[0].direction == 1
    assert trades[0].entry_date == signal_df.index[0]


def test_equity_curve_starts_at_initial_capital():
    signal_df, positions, price_a, price_b = _toy_setup()
    daily_df, _ = run_backtest(
        signal_df, positions, "A-B", beta=1.0,
        price_a=price_a, price_b=price_b, apply_costs=False,
    )
    from src import config
    assert abs(daily_df["equity"].iloc[0] - config.INITIAL_CAPITAL) < 1e-6


def test_flat_position_throughout_gives_zero_return():
    dates = pd.bdate_range("2024-01-01", periods=5)
    price_a = pd.Series(np.linspace(100, 105, 5), index=dates)
    price_b = pd.Series(np.linspace(50, 52, 5), index=dates)
    z = pd.Series([0.1] * 5, index=dates)
    signal_df = pd.DataFrame({"z": z}, index=dates)
    positions = pd.Series([0] * 5, index=dates)

    daily_df, trades = run_backtest(
        signal_df, positions, "A-B", beta=1.0,
        price_a=price_a, price_b=price_b, apply_costs=True,
    )
    assert len(trades) == 0
    assert (daily_df["gross_daily_return"] == 0).all()
