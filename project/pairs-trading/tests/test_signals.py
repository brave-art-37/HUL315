"""
Unit tests for src/signals.py.
Run with: pytest tests/ -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.signals import generate_positions, compute_zscore_series, FrozenPairParams


def test_entry_long_when_z_below_negative_entry():
    z = pd.Series([0.0, -2.5, -2.5, -2.5])
    pos = generate_positions(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    assert pos.iloc[1] == 1
    assert pos.iloc[2] == 1


def test_entry_short_when_z_above_positive_entry():
    z = pd.Series([0.0, 2.5, 2.5, 2.5])
    pos = generate_positions(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    assert pos.iloc[1] == -1


def test_exit_when_z_reverts_to_band():
    z = pd.Series([0.0, -2.5, -0.3, -0.3])
    pos = generate_positions(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    assert pos.iloc[1] == 1
    assert pos.iloc[2] == 0  # reverted inside exit band -> flat


def test_stop_when_z_blows_through_stop_threshold():
    z = pd.Series([0.0, -2.5, -4.0, -4.0])
    pos = generate_positions(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    assert pos.iloc[1] == 1
    assert pos.iloc[2] == 0  # stopped out


def test_no_position_when_z_stays_inside_entry_band():
    z = pd.Series([0.0, 0.5, -0.5, 1.0, -1.0])
    pos = generate_positions(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    assert (pos == 0).all()


def test_nan_z_produces_flat_position():
    z = pd.Series([np.nan, np.nan, -2.5])
    pos = generate_positions(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    assert pos.iloc[0] == 0
    assert pos.iloc[1] == 0


def test_compute_zscore_series_causality():
    """z_t must depend only on prices up to and including t."""
    dates = pd.bdate_range("2020-01-01", periods=5)
    log_prices = pd.DataFrame({
        "A": [4.0, 4.01, 4.02, 4.10, 4.11],
        "B": [3.0, 3.00, 3.00, 3.00, 3.00],
    }, index=dates)
    params = FrozenPairParams(stock_a="A", stock_b="B", beta=1.0, mu=1.0, sigma=0.01)

    out_full = compute_zscore_series(log_prices, params)
    out_partial = compute_zscore_series(log_prices.iloc[:3], params)

    # z at t=0,1,2 must be identical whether or not future rows exist
    pd.testing.assert_series_equal(out_full["z"].iloc[:3], out_partial["z"], check_names=False)
