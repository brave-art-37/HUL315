"""
stationarity.py
================
Augmented Dickey-Fuller stationarity test on the OLS spread, plus a
half-life-of-mean-reversion diagnostic.

H0: the spread contains a unit root (non-stationary / no mean reversion)
Ha: the spread is stationary

Rejecting H0 (low p-value) is evidence CONSISTENT WITH mean reversion.
It is not proof, and it does not guarantee the spread will be
profitable to trade -- statistical significance != economic
significance. See report.md, Section "Limitations".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller


@dataclass
class ADFResult:
    adf_stat: float
    p_value: float
    n_obs: int
    n_lags: int
    critical_values: dict
    is_stationary: bool  # at the configured significance threshold


def run_adf_test(spread: pd.Series, pvalue_threshold: float, regression: str = "c",
                  autolag: str = "AIC") -> ADFResult:
    spread = spread.dropna()
    result = adfuller(spread.values, regression=regression, autolag=autolag)
    adf_stat, p_value, n_lags, n_obs = result[0], result[1], result[2], result[3]
    crit_values = result[4]

    return ADFResult(
        adf_stat=adf_stat,
        p_value=p_value,
        n_obs=n_obs,
        n_lags=n_lags,
        critical_values=crit_values,
        is_stationary=bool(p_value < pvalue_threshold),
    )


def estimate_half_life(spread: pd.Series) -> float | None:
    """
    Standard linear AR(1) approximation of mean-reversion speed:

        Delta S_t = a + b * S_(t-1) + u_t

    If b < 0:  half_life = -ln(2) / b   (in periods, i.e. trading days)

    Returns None if b >= 0 (no mean-reverting signal found -- half-life
    is undefined / infinite in that case). This is a DIAGNOSTIC /
    filtering metric only; no dynamic strategy is built around it.
    """
    spread = spread.dropna()
    spread_lag = spread.shift(1).dropna()
    spread_diff = spread.diff().dropna()

    # align
    spread_lag = spread_lag.loc[spread_diff.index]

    X = sm.add_constant(spread_lag.values)
    y = spread_diff.values

    model = sm.OLS(y, X).fit()
    b = model.params[1]

    if b >= 0:
        return None

    half_life = -np.log(2) / b
    return float(half_life)
