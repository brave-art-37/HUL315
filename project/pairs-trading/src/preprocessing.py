"""
preprocessing.py
=================
Chronological train/test split and log-price transform.

CRITICAL: the split happens once, here, and every downstream module
(pair_selection, regression, stationarity) is only ever handed the
TRAIN slice for parameter estimation. The TEST slice is touched only
by signals.py / backtest.py, using parameters frozen from TRAIN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def train_test_split_chronological(
    df: pd.DataFrame, train_ratio: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits a date-indexed DataFrame into (train, test) using the actual
    available dates -- no forced calendar dates that may not exist in
    the data.
    """
    n = len(df)
    split_idx = int(np.floor(n * train_ratio))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def to_log_prices(df: pd.DataFrame) -> pd.DataFrame:
    return np.log(df)
