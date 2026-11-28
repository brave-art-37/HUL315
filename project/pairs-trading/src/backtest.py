"""
backtest.py
===========
A small, transparent, hand-written backtest engine for a single pair.
Deliberately NOT a black-box library -- every line of P&L accounting
is visible and auditable here.

Position convention
--------------------
position = +1 ("long the spread"):
    long  1 unit notional of stock A
    short beta units notional of stock B   (beta = frozen hedge ratio)

position = -1 ("short the spread"):
    short 1 unit notional of stock A
    long  beta units notional of stock B

This is a ONE-UNIT-OF-A notional convention: the trade is not perfectly
dollar-neutral unless beta * price_B == price_A, but weighting B's leg
by beta (the OLS hedge ratio, estimated in log-price space) is the
standard approximate-neutrality convention for this kind of strategy.
It is an approximation, not an exact market-neutral guarantee -- see
report.md Limitations.

Costs
-----
transaction_cost_bps and slippage_bps are each applied PER LEG, PER
SIDE (i.e. once when opening a leg, once when closing it), on that
leg's traded notional. Both legs (A and B) incur costs independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config


@dataclass
class Trade:
    pair: str
    direction: int  # +1 long spread, -1 short spread
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp | None
    entry_z: float
    exit_z: float | None
    entry_price_a: float
    entry_price_b: float
    exit_price_a: float | None
    exit_price_b: float | None
    beta: float
    holding_days: int | None = None
    gross_return: float | None = None
    transaction_cost: float | None = None
    slippage: float | None = None
    net_return: float | None = None


def run_backtest(
    signal_df: pd.DataFrame,
    positions: pd.Series,
    pair_label: str,
    beta: float,
    price_a: pd.Series,
    price_b: pd.Series,
    apply_costs: bool = True,
    transaction_cost_bps: float = config.TRANSACTION_COST_BPS,
    slippage_bps: float = config.SLIPPAGE_BPS,
) -> tuple[pd.DataFrame, list[Trade]]:
    """
    Vectorized-per-day P&L with an explicit trade log built from the
    same position series -- so daily P&L and the trade log are
    guaranteed consistent by construction (they're derived from the
    same `positions` array).

    Returns:
        daily_df: date-indexed DataFrame with position, daily leg
                   returns, gross P&L, cost drag, net P&L, cumulative
                   P&L (equity curve), drawdown.
        trades:    list of Trade objects (one per round-trip).
    """
    dates = signal_df.index
    z = signal_df["z"]

    ret_a = price_a.pct_change().reindex(dates)
    ret_b = price_b.pct_change().reindex(dates)

    prev_position = positions.shift(1).fillna(0)

    # Daily gross P&L (in return units) of holding YESTERDAY's position
    # through TODAY's price move -- this is what makes it non-look-ahead:
    # the position decided using z_t is only put ON for the NEXT bar's return.
    leg_a_ret = prev_position * ret_a
    leg_b_ret = -prev_position * beta * ret_b
    gross_daily_ret = leg_a_ret + leg_b_ret

    # Trade-boundary detection for cost application
    position_change = positions.diff().fillna(positions.iloc[0])
    is_entry = (prev_position == 0) & (positions != 0)
    is_exit = (prev_position != 0) & (positions == 0)
    is_flip = (prev_position != 0) & (positions != 0) & (positions != prev_position)

    cost_per_leg_side = (transaction_cost_bps + slippage_bps) / 10000.0 if apply_costs else 0.0

    # Cost notional: 1 unit of A's leg + beta units of B's leg, charged
    # whenever a leg is opened or closed (a flip = simultaneous close+open).
    daily_cost = pd.Series(0.0, index=dates)
    turnover_events = (is_entry.astype(int) + is_exit.astype(int) + 2 * is_flip.astype(int))
    daily_cost = turnover_events * cost_per_leg_side * (1 + abs(beta))

    net_daily_ret = gross_daily_ret - daily_cost

    daily_df = pd.DataFrame({
        "position": positions,
        "z": z,
        "ret_a": ret_a,
        "ret_b": ret_b,
        "gross_daily_return": gross_daily_ret,
        "cost": daily_cost,
        "net_daily_return": net_daily_ret,
    }, index=dates)

    daily_df["gross_daily_return"] = daily_df["gross_daily_return"].fillna(0.0)
    daily_df["net_daily_return"] = daily_df["net_daily_return"].fillna(0.0)

    daily_df["cum_gross_return"] = (1 + daily_df["gross_daily_return"]).cumprod() - 1
    daily_df["cum_net_return"] = (1 + daily_df["net_daily_return"]).cumprod() - 1

    equity_curve = config.INITIAL_CAPITAL * (1 + daily_df["cum_net_return"])
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    daily_df["equity"] = equity_curve
    daily_df["drawdown"] = drawdown

    trades = _extract_trade_log(
        daily_df, pair_label, beta, price_a, price_b,
        transaction_cost_bps, slippage_bps, apply_costs
    )

    return daily_df, trades


def _extract_trade_log(
    daily_df: pd.DataFrame,
    pair_label: str,
    beta: float,
    price_a: pd.Series,
    price_b: pd.Series,
    transaction_cost_bps: float,
    slippage_bps: float,
    apply_costs: bool,
) -> list[Trade]:
    """Reconstructs discrete round-trip trades from the position series."""
    trades = []
    position = daily_df["position"]
    in_trade = False
    entry_idx = None
    direction = 0

    for i, date in enumerate(daily_df.index):
        pos = position.iloc[i]
        prev_pos = position.iloc[i - 1] if i > 0 else 0

        if not in_trade and pos != 0 and prev_pos == 0:
            in_trade = True
            entry_idx = i
            direction = int(pos)

        elif in_trade and pos == 0 and prev_pos != 0:
            exit_idx = i
            entry_date = daily_df.index[entry_idx]
            exit_date = date

            entry_price_a = price_a.loc[entry_date]
            entry_price_b = price_b.loc[entry_date]
            exit_price_a = price_a.loc[exit_date]
            exit_price_b = price_b.loc[exit_date]

            leg_a_ret = direction * (exit_price_a / entry_price_a - 1)
            leg_b_ret = -direction * beta * (exit_price_b / entry_price_b - 1)
            gross_return = leg_a_ret + leg_b_ret

            cost_bps_total = (transaction_cost_bps + slippage_bps) / 10000.0 if apply_costs else 0.0
            total_cost = 2 * cost_bps_total * (1 + abs(beta))  # entry + exit, both legs
            net_return = gross_return - total_cost

            trades.append(Trade(
                pair=pair_label,
                direction=direction,
                entry_date=entry_date,
                exit_date=exit_date,
                entry_z=daily_df["z"].loc[entry_date],
                exit_z=daily_df["z"].loc[exit_date],
                entry_price_a=entry_price_a,
                entry_price_b=entry_price_b,
                exit_price_a=exit_price_a,
                exit_price_b=exit_price_b,
                beta=beta,
                holding_days=(exit_date - entry_date).days,
                gross_return=gross_return,
                transaction_cost=cost_bps_total * (1 + abs(beta)),
                slippage=0.0,  # slippage folded into transaction_cost above (see cost_bps_total)
                net_return=net_return,
            ))
            in_trade = False

    return trades
