"""
performance.py
===============
Standard performance metrics computed directly from backtest output.
Every number here comes from an actual run -- nothing is hard-coded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.backtest import Trade


def compute_performance_metrics(
    daily_df: pd.DataFrame,
    trades: list[Trade],
    return_col: str = "net_daily_return",
) -> dict:
    daily_ret = daily_df[return_col]
    n_days = len(daily_ret)

    total_return = daily_df["equity"].iloc[-1] / config.INITIAL_CAPITAL - 1 if n_days else np.nan

    ann_factor = config.TRADING_DAYS_PER_YEAR
    mean_daily = daily_ret.mean()
    std_daily = daily_ret.std()

    annualized_return = (1 + mean_daily) ** ann_factor - 1 if n_days else np.nan
    annualized_vol = std_daily * np.sqrt(ann_factor) if n_days else np.nan
    sharpe = (mean_daily / std_daily) * np.sqrt(ann_factor) if std_daily and std_daily > 0 else np.nan

    max_drawdown = daily_df["drawdown"].min() if "drawdown" in daily_df else np.nan

    n_trades = len(trades)
    if n_trades > 0:
        trade_returns = np.array([t.net_return for t in trades])
        win_rate = float((trade_returns > 0).mean())
        avg_trade_return = float(trade_returns.mean())
        median_trade_return = float(np.median(trade_returns))
        avg_holding_days = float(np.mean([t.holding_days for t in trades]))

        gains = trade_returns[trade_returns > 0].sum()
        losses = -trade_returns[trade_returns < 0].sum()
        profit_factor = float(gains / losses) if losses > 0 else np.nan
    else:
        win_rate = avg_trade_return = median_trade_return = avg_holding_days = profit_factor = np.nan

    turnover = float((daily_df["position"].diff().abs() > 0).sum()) if "position" in daily_df else np.nan

    return {
        "n_trades": n_trades,
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "avg_trade_return": avg_trade_return,
        "median_trade_return": median_trade_return,
        "avg_holding_days": avg_holding_days,
        "profit_factor": profit_factor,
        "turnover_events": turnover,
    }


def trades_to_dataframe(trades: list[Trade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(columns=[
            "pair", "direction", "entry_date", "exit_date", "entry_z", "exit_z",
            "holding_days", "gross_return", "transaction_cost", "slippage", "net_return",
        ])
    rows = []
    for t in trades:
        rows.append({
            "pair": t.pair,
            "direction": "LONG_SPREAD" if t.direction == 1 else "SHORT_SPREAD",
            "entry_date": t.entry_date,
            "exit_date": t.exit_date,
            "entry_z": t.entry_z,
            "exit_z": t.exit_z,
            "holding_days": t.holding_days,
            "gross_return": t.gross_return,
            "transaction_cost": t.transaction_cost,
            "slippage": t.slippage,
            "net_return": t.net_return,
        })
    return pd.DataFrame(rows)
