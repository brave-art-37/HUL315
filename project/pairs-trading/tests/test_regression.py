"""
Unit tests for src/regression.py.
Run with: pytest tests/ -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.regression import estimate_hedge_ratio, compute_spread


def _make_known_pair(n=500, true_beta=1.5, true_alpha=0.3, noise_std=0.01, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    log_b = pd.Series(np.cumsum(rng.normal(0, 0.01, n)) + 4.0, index=dates)
    noise = rng.normal(0, noise_std, n)
    log_a = true_alpha + true_beta * log_b + noise
    return log_a, log_b, true_beta, true_alpha


def test_ols_recovers_known_beta_approximately():
    log_a, log_b, true_beta, true_alpha = _make_known_pair()
    result = estimate_hedge_ratio(log_a, log_b, ("A", "B"))
    assert abs(result.beta - true_beta) < 0.05
    assert abs(result.alpha - true_alpha) < 0.05


def test_ols_r_squared_high_for_strong_relationship():
    log_a, log_b, _, _ = _make_known_pair(noise_std=0.001)
    result = estimate_hedge_ratio(log_a, log_b, ("A", "B"))
    assert result.r_squared > 0.95


def test_ols_beta_pvalue_significant_for_real_relationship():
    log_a, log_b, _, _ = _make_known_pair()
    result = estimate_hedge_ratio(log_a, log_b, ("A", "B"))
    assert result.beta_pvalue < 0.001


def test_compute_spread_matches_definition():
    log_a, log_b, true_beta, _ = _make_known_pair()
    beta = 1.2
    spread = compute_spread(log_a, log_b, beta)
    expected = log_a - beta * log_b
    pd.testing.assert_series_equal(spread, expected, check_names=False)


def test_ols_result_n_obs_matches_input_length():
    log_a, log_b, _, _ = _make_known_pair(n=250)
    result = estimate_hedge_ratio(log_a, log_b, ("A", "B"))
    assert result.n_obs == 250
