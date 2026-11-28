"""
pair_selection.py
==================
Generates all N*(N-1)/2 candidate pairs, pre-filters by TRAIN-only
correlation, then screens survivors with OLS + ADF -- all on TRAIN
data only.

Correlation is a pre-filter, not a selection criterion by itself:
correlation is NOT cointegration. A pair can be highly correlated
(they trend together) while having a spread that never mean-reverts.
The ADF test on the OLS residual is what actually tests for the
mean-reverting property that the strategy depends on.
"""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from src import config
from src.regression import estimate_hedge_ratio, compute_spread
from src.stationarity import run_adf_test, estimate_half_life


def generate_candidate_pairs(tickers: list[str]) -> list[tuple[str, str]]:
    return list(combinations(tickers, 2))


def correlation_prefilter(
    train_prices: pd.DataFrame, pairs: list[tuple[str, str]], threshold: float
) -> list[tuple[str, str]]:
    """Filters pairs by abs(Pearson correlation) on TRAIN prices only."""
    corr_matrix = train_prices.corr()
    survivors = []
    for a, b in pairs:
        corr = corr_matrix.loc[a, b]
        if abs(corr) >= threshold:
            survivors.append((a, b))
    return survivors


def screen_pairs(
    train_log_prices: pd.DataFrame,
    pairs: list[tuple[str, str]],
    adf_pvalue_threshold: float,
) -> pd.DataFrame:
    """
    Runs OLS + ADF on every correlation-surviving pair, on TRAIN data
    only. Returns a full, transparent statistics table for ALL
    candidates screened -- not just the ones that pass -- so the
    screening logic can be audited.
    """
    rows = []
    train_prices_level = train_log_prices  # already log

    for a, b in pairs:
        log_a = train_log_prices[a]
        log_b = train_log_prices[b]

        hedge = estimate_hedge_ratio(log_a, log_b, (a, b))
        spread = compute_spread(log_a, log_b, hedge.beta)

        adf = run_adf_test(spread, adf_pvalue_threshold,
                            regression=config.ADF_REGRESSION,
                            autolag=config.ADF_AUTOLAG)
        half_life = estimate_half_life(spread)

        raw_corr = train_log_prices[[a, b]].corr().iloc[0, 1]

        rows.append({
            "stock_a": a,
            "stock_b": b,
            "pair": f"{a}-{b}",
            "correlation": raw_corr,
            "alpha": hedge.alpha,
            "beta": hedge.beta,
            "beta_se": hedge.beta_se,
            "beta_tstat": hedge.beta_tstat,
            "beta_pvalue": hedge.beta_pvalue,
            "beta_ci_low": hedge.beta_ci_low,
            "beta_ci_high": hedge.beta_ci_high,
            "r_squared": hedge.r_squared,
            "n_obs": hedge.n_obs,
            "adf_stat": adf.adf_stat,
            "adf_pvalue": adf.p_value,
            "adf_n_lags": adf.n_lags,
            "stationary": adf.is_stationary,
            "spread_mean": spread.mean(),
            "spread_std": spread.std(),
            "half_life_days": half_life,
        })

    df = pd.DataFrame(rows)
    return df.sort_values(["stationary", "adf_pvalue"], ascending=[False, True]).reset_index(drop=True)


def select_final_pairs(screening_table: pd.DataFrame, max_pairs: int) -> pd.DataFrame:
    """
    Transparent screening rule (stated explicitly, not hand-picked):
    keep pairs where stationary == True, ranked by ascending ADF
    p-value (strongest evidence of mean reversion first), take the
    top `max_pairs`. No further discretionary "best pair" judgment.
    """
    passed = screening_table[screening_table["stationary"]].copy()
    passed = passed.sort_values("adf_pvalue", ascending=True)
    return passed.head(max_pairs).reset_index(drop=True)
