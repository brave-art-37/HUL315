"""
regression.py
=============
OLS hedge-ratio estimation between log-price series of a candidate pair.

Model:
    log(A_t) = alpha + beta * log(B_t) + epsilon_t

`beta` is the estimated hedge ratio, NOT a causal effect -- it says
"log(A) has historically moved beta units for every unit move in
log(B), on average, over the training window." The spread is then:

    spread_t = log(A_t) - beta_hat * log(B_t)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class OLSHedgeResult:
    pair: tuple[str, str]
    alpha: float
    beta: float
    beta_se: float
    beta_tstat: float
    beta_pvalue: float
    beta_ci_low: float
    beta_ci_high: float
    r_squared: float
    n_obs: int
    residuals: pd.Series  # the spread, indexed like the input


def estimate_hedge_ratio(log_a: pd.Series, log_b: pd.Series, pair: tuple[str, str]) -> OLSHedgeResult:
    """
    Fits log_a = alpha + beta * log_b + eps via OLS (statsmodels), on
    whatever slice of data it's given (caller must pass TRAIN-only data
    for parameter estimation, per the anti-leakage rule in config/main).
    """
    y = log_a.values
    X = sm.add_constant(log_b.values)  # column 0 = const (alpha), column 1 = beta

    model = sm.OLS(y, X).fit()

    alpha_hat = model.params[0]
    beta_hat = model.params[1]
    beta_se = model.bse[1]
    beta_t = model.tvalues[1]
    beta_p = model.pvalues[1]
    ci = model.conf_int(alpha=0.05)
    beta_ci_low, beta_ci_high = ci[1][0], ci[1][1]
    r2 = model.rsquared

    residuals = pd.Series(model.resid, index=log_a.index, name="spread")

    return OLSHedgeResult(
        pair=pair,
        alpha=alpha_hat,
        beta=beta_hat,
        beta_se=beta_se,
        beta_tstat=beta_t,
        beta_pvalue=beta_p,
        beta_ci_low=beta_ci_low,
        beta_ci_high=beta_ci_high,
        r_squared=r2,
        n_obs=int(model.nobs),
        residuals=residuals,
    )


def compute_spread(log_a: pd.Series, log_b: pd.Series, beta: float) -> pd.Series:
    """
    Applies a FROZEN beta -- estimated on train data only -- to any
    slice of data (train or test) to produce the spread series:

        spread_t = log(A_t) - beta_hat * log(B_t)

    Alpha is estimated during OLS for diagnostic completeness (R^2,
    t-stat, residual analysis) but is not subtracted here: the traded
    spread uses this simpler definition, and the constant offset it
    implies is absorbed into the frozen training mean (mu) used for
    the z-score in signals.py.
    """
    return log_a - beta * log_b
