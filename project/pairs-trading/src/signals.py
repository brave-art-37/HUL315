"""
signals.py
==========
Generates the z-score series and discrete trading signal for a
selected pair, using beta / mu / sigma FROZEN from the training
window. These parameters are never re-estimated on test data --
doing so would leak test-period information into the strategy and
overstate performance (see config.py note + report.md Anti-Bias
section).

Signal generation is strictly causal: z_t is computed only from
prices up to and including time t, so no future information is used
to decide the position held at time t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.regression import compute_spread


@dataclass
class FrozenPairParams:
    stock_a: str
    stock_b: str
    beta: float
    mu: float     # train spread mean
    sigma: float  # train spread std


def freeze_pair_params(pair_row: pd.Series) -> FrozenPairParams:
    return FrozenPairParams(
        stock_a=pair_row["stock_a"],
        stock_b=pair_row["stock_b"],
        beta=pair_row["beta"],
        mu=pair_row["spread_mean"],
        sigma=pair_row["spread_std"],
    )


def compute_zscore_series(
    log_prices: pd.DataFrame, params: FrozenPairParams
) -> pd.DataFrame:
    """
    log_prices: log-price DataFrame covering whatever window you want
    signals for (typically the TEST window, but can include a short
    train tail purely for continuity of plotting -- never for
    re-estimating beta/mu/sigma).
    """
    log_a = log_prices[params.stock_a]
    log_b = log_prices[params.stock_b]

    spread = compute_spread(log_a, log_b, params.beta)
    z = (spread - params.mu) / params.sigma

    out = pd.DataFrame({
        "log_a": log_a,
        "log_b": log_b,
        "spread": spread,
        "z": z,
    })
    return out


def generate_positions(
    z: pd.Series, entry_z: float, exit_z: float, stop_z: float
) -> pd.Series:
    """
    Stateful, bar-by-bar (no look-ahead) position generator.

    State machine per bar t, using only z_t (available at close of t):
      - flat & z_t > +entry_z   -> enter SHORT spread (-1)
      - flat & z_t < -entry_z   -> enter LONG spread  (+1)
      - in position & |z_t| < exit_z -> flat (take profit / mean reached)
      - in position & |z_t| > stop_z -> flat (stop-loss / spread breakdown)
      - otherwise -> hold current state

    Returns a position series: +1 = long spread (long A, short beta*B),
    -1 = short spread (short A, long beta*B), 0 = flat.
    """
    position = 0
    positions = []

    for z_t in z:
        if pd.isna(z_t):
            positions.append(0)
            continue

        if position == 0:
            if z_t > entry_z:
                position = -1
            elif z_t < -entry_z:
                position = 1
        else:
            if abs(z_t) < exit_z:
                position = 0
            elif abs(z_t) > stop_z:
                position = 0

        positions.append(position)

    return pd.Series(positions, index=z.index, name="position")
