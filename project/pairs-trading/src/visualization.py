"""
visualization.py
=================
All plots required by the project spec, saved under figures/.
Every plot generated from synthetic fallback data is saved with a
_SYNTHETIC suffix and titled accordingly, so it can never be mistaken
for a live-market chart.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

from src import config

sns.set_theme(style="whitegrid", context="talk", font_scale=0.7)


def _tag(label: str, synthetic: bool) -> str:
    return f"{label}_SYNTHETIC" if synthetic else label


def _save(fig, name: str):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_price_series(price_a, price_b, stock_a, stock_b, synthetic, suffix=""):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(price_a.index, price_a.values, label=stock_a)
    ax.plot(price_b.index, price_b.values, label=stock_b)
    title = f"Price Series: {stock_a} vs {stock_b}"
    if synthetic:
        title += "  [SYNTHETIC DATA]"
    ax.set_title(title)
    ax.set_xlabel("Date"); ax.set_ylabel("Price")
    ax.legend()
    return _save(fig, _tag(f"01_price_series{suffix}", synthetic))


def plot_ols_relationship(log_a, log_b, alpha, beta, stock_a, stock_b, synthetic, suffix=""):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(log_b, log_a, s=8, alpha=0.4)
    x_line = np.linspace(log_b.min(), log_b.max(), 50)
    y_line = alpha + beta * x_line
    ax.plot(x_line, y_line, color="red", linewidth=2,
            label=f"OLS fit: β={beta:.3f}")
    title = f"OLS Relationship: log({stock_a}) ~ log({stock_b})"
    if synthetic:
        title += "  [SYNTHETIC]"
    ax.set_title(title)
    ax.set_xlabel(f"log({stock_b})"); ax.set_ylabel(f"log({stock_a})")
    ax.legend()
    return _save(fig, _tag(f"02_ols_relationship{suffix}", synthetic))


def plot_spread(spread, mu, stock_a, stock_b, synthetic, suffix=""):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(spread.index, spread.values, linewidth=1)
    ax.axhline(mu, color="red", linestyle="--", label=f"train mean = {mu:.4f}")
    title = f"Spread: log({stock_a}) - β·log({stock_b})"
    if synthetic:
        title += "  [SYNTHETIC]"
    ax.set_title(title)
    ax.legend()
    return _save(fig, _tag(f"03_spread{suffix}", synthetic))


def plot_zscore(z, entry_z, exit_z, stop_z, stock_a, stock_b, synthetic, suffix=""):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(z.index, z.values, linewidth=1, color="black", label="z-score")
    ax.axhline(entry_z, color="red", linestyle="--", label=f"entry (+{entry_z})")
    ax.axhline(-entry_z, color="red", linestyle="--")
    ax.axhline(exit_z, color="green", linestyle=":", label=f"exit (±{exit_z})")
    ax.axhline(-exit_z, color="green", linestyle=":")
    ax.axhline(stop_z, color="purple", linestyle="-.", alpha=0.6, label=f"stop (±{stop_z})")
    ax.axhline(-stop_z, color="purple", linestyle="-.", alpha=0.6)
    ax.axhline(0, color="gray", linewidth=0.8)
    title = f"Z-score: {stock_a}-{stock_b}"
    if synthetic:
        title += "  [SYNTHETIC]"
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=3)
    return _save(fig, _tag(f"04_zscore{suffix}", synthetic))


def plot_entry_exit(z, positions, stock_a, stock_b, synthetic, suffix=""):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(z.index, z.values, linewidth=1, color="black", label="z-score")

    entries_long = (positions.diff() == 1) & (positions == 1)
    entries_short = (positions.diff() == -1) & (positions == -1)
    exits = (positions == 0) & (positions.shift(1) != 0)

    ax.scatter(z.index[entries_long], z[entries_long], marker="^", color="green", s=60, label="Enter Long Spread", zorder=5)
    ax.scatter(z.index[entries_short], z[entries_short], marker="v", color="red", s=60, label="Enter Short Spread", zorder=5)
    ax.scatter(z.index[exits], z[exits], marker="x", color="blue", s=60, label="Exit", zorder=5)
    ax.axhline(0, color="gray", linewidth=0.8)
    title = f"Entry/Exit Markers: {stock_a}-{stock_b}"
    if synthetic:
        title += "  [SYNTHETIC]"
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, _tag(f"05_entry_exit{suffix}", synthetic))


def plot_equity_curve(equity_with_costs, equity_without_costs, stock_a, stock_b, synthetic, suffix=""):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(equity_with_costs.index, equity_with_costs.values, label="Net of costs")
    ax.plot(equity_without_costs.index, equity_without_costs.values, label="Gross (no costs)", alpha=0.7)
    title = f"Equity Curve: {stock_a}-{stock_b}"
    if synthetic:
        title += "  [SYNTHETIC]"
    ax.set_title(title)
    ax.set_ylabel("Equity (INR)")
    ax.legend()
    return _save(fig, _tag(f"06_equity_curve{suffix}", synthetic))


def plot_drawdown(drawdown, stock_a, stock_b, synthetic, suffix=""):
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.fill_between(drawdown.index, drawdown.values * 100, 0, color="red", alpha=0.4)
    title = f"Drawdown: {stock_a}-{stock_b}"
    if synthetic:
        title += "  [SYNTHETIC]"
    ax.set_title(title)
    ax.set_ylabel("Drawdown (%)")
    return _save(fig, _tag(f"07_drawdown{suffix}", synthetic))


def plot_correlation_heatmap(train_prices, synthetic):
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = train_prices.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                vmin=-1, vmax=1, square=True)
    title = "Pairwise Correlation Heatmap (Train)"
    if synthetic:
        title += "  [SYNTHETIC]"
    ax.set_title(title)
    return _save(fig, _tag("08_correlation_heatmap", synthetic))


def plot_screening_table(screening_df, synthetic, top_n=15):
    fig, ax = plt.subplots(figsize=(12, min(0.5 * top_n + 1.5, 10)))
    ax.axis("off")
    show_cols = ["pair", "correlation", "beta", "r_squared", "adf_stat",
                 "adf_pvalue", "stationary", "half_life_days"]
    table_df = screening_df[show_cols].head(top_n).round(4)
    tbl = ax.table(cellText=table_df.values, colLabels=table_df.columns,
                    cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    title = "Pair Screening Table (top rows)"
    if synthetic:
        title += "  [SYNTHETIC]"
    ax.set_title(title, pad=20)
    return _save(fig, _tag("09_screening_table", synthetic))


def plot_trade_return_distribution(trade_returns, stock_a, stock_b, synthetic, suffix=""):
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(trade_returns) > 0:
        sns.histplot(trade_returns, bins=min(20, max(5, len(trade_returns))), ax=ax, kde=True)
    ax.axvline(0, color="red", linestyle="--")
    title = f"Trade Return Distribution: {stock_a}-{stock_b}"
    if synthetic:
        title += "  [SYNTHETIC]"
    ax.set_title(title)
    ax.set_xlabel("Net trade return")
    return _save(fig, _tag(f"10_trade_return_distribution{suffix}", synthetic))


def plot_residual_diagnostics(residuals, stock_a, stock_b, synthetic, suffix=""):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(residuals.index, residuals.values, linewidth=1)
    axes[0].axhline(residuals.mean(), color="red", linestyle="--")
    axes[0].set_title("OLS Residuals over Time")

    sns.histplot(residuals.values, bins=30, kde=True, ax=axes[1])
    axes[1].set_title(f"Residual Histogram (mean={residuals.mean():.4f}, "
                       f"std={residuals.std():.4f})")

    fig.suptitle(f"Residual Diagnostics: {stock_a}-{stock_b}" + ("  [SYNTHETIC]" if synthetic else ""))
    fig.tight_layout()
    return _save(fig, _tag(f"11_residual_diagnostics{suffix}", synthetic))
