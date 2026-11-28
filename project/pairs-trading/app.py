from __future__ import annotations

from datetime import date
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.pairlab_engine import (
    BANK_UNIVERSE,
    BENCHMARKS,
    DataDownloadError,
    download_close_data,
    clean_stock_panel,
    chronological_split,
    candidate_pair_analysis,
    analyze_cointegration,
    make_test_signal,
    backtest_pair,
    benchmark_comparison,
    save_run_outputs,
)

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="PairLab | Statistical Arbitrage Research",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px;}
      .pairlab-hero {padding: 1.25rem 1.45rem; border-radius: 18px;
        background: linear-gradient(115deg, rgba(18, 45, 70, .98), rgba(21, 112, 110, .92));
        color: #ffffff; margin-bottom: 1rem;}
      .pairlab-hero h1 {font-size: 2.15rem; margin: 0 0 .25rem 0; color: #ffffff;}
      .pairlab-hero p {margin: .15rem 0 0 0; color: #d7e8ee; font-size: 1rem;}
      .pairlab-step {font-size: .74rem; text-transform: uppercase; letter-spacing: .1em;
        font-weight: 750; color: #16817a; margin-bottom: .25rem;}
      div[data-testid="stMetric"] {background: rgba(127, 127, 127, .05); border: 1px solid rgba(127,127,127,.17);
        padding: .75rem .9rem; border-radius: 12px;}
      div[data-testid="stMetricLabel"] {font-size: .82rem;}
      hr {margin: 1rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_download(tickers: tuple[str, ...], start_iso: str, end_iso: str):
    return download_close_data(list(tickers), date.fromisoformat(start_iso), date.fromisoformat(end_iso))


def csv_bytes(df: pd.DataFrame, index: bool = True) -> bytes:
    return df.to_csv(index=index).encode("utf-8")


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def money(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"₹{x:,.0f}"


def pct(x: float, digits: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x * 100:.{digits}f}%"


def num(x: float, digits: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.{digits}f}"


def save_downloaded_data(stock_prices: pd.DataFrame, benchmark_prices: pd.DataFrame, start: date, end: date) -> Path:
    ticker_key = "|".join(stock_prices.columns) + f"|{start}|{end}"
    token = hashlib.sha1(ticker_key.encode()).hexdigest()[:10]
    out = ROOT / "data" / "raw" / f"pairlab_bank_closes_{token}"
    out.mkdir(parents=True, exist_ok=True)
    stock_prices.to_csv(out / "selected_stocks_adjusted_close.csv")
    benchmark_prices.to_csv(out / "benchmark_index_close.csv")
    metadata = {
        "source": "Yahoo Finance via yfinance",
        "stock_tickers": list(stock_prices.columns),
        "benchmarks": list(benchmark_prices.columns),
        "start_date_inclusive": str(start),
        "end_date_inclusive": str(end),
        "stock_price_field": "Close from auto_adjust=True daily bars",
        "synthetic_fallback": False,
    }
    (out / "download_metadata.json").write_text(json.dumps(metadata, indent=2))
    return out


def show_step(number: str, title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="pairlab-step">Step {number}</div>', unsafe_allow_html=True)
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)


def fig_style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=18, r=18, t=44, b=22),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(130,145,160,0.16)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(130,145,160,0.16)")
    return fig


# ---------------- Sidebar: experiment configuration ----------------
st.sidebar.markdown("# PairLab")
st.sidebar.caption("Statistical arbitrage research workbench")
st.sidebar.divider()
st.sidebar.markdown("### 01 · Universe & data")
all_tickers = list(BANK_UNIVERSE.keys())
default_tickers = all_tickers  # Start with the full configured 14-stock universe[:5]
selected_tickers = st.sidebar.multiselect(
    "NIFTY Bank stocks (select 2–14)",
    options=all_tickers,
    default=default_tickers,
    max_selections=14,
    format_func=lambda ticker: f"{BANK_UNIVERSE[ticker]} · {ticker.replace('.NS', '')}",
    help="The stock list is a configured snapshot and may change when the index is rebalanced. Select fewer stocks to narrow the search, or keep all 14 to screen up to 91 pairs.",
)
if selected_tickers:
    possible_pair_count = len(selected_tickers) * (len(selected_tickers) - 1) // 2
    st.sidebar.caption(f"{len(selected_tickers)} selected stocks → {possible_pair_count} possible pairs before filtering")
start_date = st.sidebar.date_input("Start date", value=date(2019, 1, 1), min_value=date(2005, 1, 1), max_value=date.today())
end_date = st.sidebar.date_input("End date (inclusive)", value=date.today(), min_value=date(2005, 1, 2), max_value=date.today())
st.sidebar.markdown("### 02 · Model parameters")
train_fraction = st.sidebar.slider("Training fraction", min_value=0.55, max_value=0.90, value=0.72, step=0.01, format="%.2f")
corr_threshold = st.sidebar.slider("Absolute return-correlation cutoff", min_value=0.30, max_value=0.99, value=0.80, step=0.01, format="%.2f")
sig_label = st.sidebar.selectbox("Cointegration significance", options=["1%", "5%", "10%"], index=1)
sig_level = {"1%": 0.01, "5%": 0.05, "10%": 0.10}[sig_label]
entry_z = st.sidebar.slider("Entry |z-score|", min_value=1.0, max_value=3.0, value=2.0, step=0.25)
exit_z = st.sidebar.slider("Exit |z-score|", min_value=0.0, max_value=1.5, value=0.5, step=0.1)
stop_z = st.sidebar.slider("Stop |z-score|", min_value=2.0, max_value=5.0, value=3.5, step=0.25)
st.sidebar.markdown("### 03 · Backtest assumptions")
transaction_cost_bps = st.sidebar.number_input("Transaction cost (bps per side)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
slippage_bps = st.sidebar.number_input("Slippage (bps per side)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
initial_capital = st.sidebar.number_input("Reference capital (INR)", min_value=10000, max_value=1000000000, value=1000000, step=100000)
run_screen = st.sidebar.button("Fetch data & screen pairs", type="primary", use_container_width=True)
st.sidebar.caption("Research simulation only · no broker connection or live orders")

# ---------------- Header ----------------
st.markdown(
    """
    <div class="pairlab-hero">
      <h1>PairLab</h1>
      <p>Interactive pairs trading · correlation screening · cointegration · OLS · out-of-sample backtesting</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write(
    "Explore statistical relationships between selected NIFTY Bank stocks. "
    "Choose a candidate pair from the training-period correlation screen, test cointegration, "
    "then inspect the OLS relationship and a cost-aware out-of-sample simulation."
)
with st.expander("Universe and methodology notes", expanded=False):
    st.markdown(
        "- The configured banking-stock list contains 14 NIFTY Bank constituents as a snapshot; NIFTY Bank is reviewed periodically. "
        "See the [official NIFTY Bank index page](https://niftyindices.com/indices/equity/sectoral-indices/nifty-bank).\n"
        "- Stock values are daily auto-adjusted closing prices from Yahoo Finance via `yfinance`; only the Close field is retained.\n"
        "- Pearson correlation is calculated from training-period daily log returns. Cointegration is tested on training-period log price levels.\n"
        "- The backtest uses a close-signal / next close-to-close return convention and modeled costs. It is not an order-book execution simulator.\n"
        "- Benchmark indices are compared using downloaded index close levels (price-return indices), while stock prices are auto-adjusted; interpretation should account for that difference."
    )

# ---------------- Data fetch + screening ----------------
if run_screen:
    if len(selected_tickers) < 2:
        st.sidebar.error("Select at least two stocks.")
    elif start_date >= end_date:
        st.sidebar.error("Start date must be earlier than end date.")
    elif not (0 <= exit_z < entry_z < stop_z):
        st.sidebar.error("Thresholds must satisfy exit < entry < stop.")
    else:
        # Clear old results before a new experiment so failed downloads cannot leave stale results looking current.
        st.session_state["pairlab_screen"] = None
        st.session_state["pairlab_analysis"] = None
        st.session_state["pairlab_coint_scan"] = None
        st.session_state.pop("pairlab_pair_select", None)
        try:
            with st.spinner("Downloading closing prices, validating dates and screening candidate pairs..."):
                stock_raw, benchmark_raw, download_status = cached_download(
                    tuple(selected_tickers), start_date.isoformat(), end_date.isoformat()
                )
                stock_prices, quality = clean_stock_panel(stock_raw[selected_tickers])
                if len(stock_prices) < 80:
                    raise ValueError(
                        f"Only {len(stock_prices)} common stock-price observations remain after alignment. "
                        "Use a longer date range or fewer stocks."
                    )
                train_prices, test_prices = chronological_split(stock_prices, train_fraction)
                corr_matrix, candidate_pairs = candidate_pair_analysis(train_prices, corr_threshold)
                saved_data_dir = save_downloaded_data(stock_prices, benchmark_raw, start_date, end_date)
                snapshot = {
                    "universe": "NIFTY Bank",
                    "stock_tickers": selected_tickers,
                    "start_date": str(start_date),
                    "end_date_inclusive": str(end_date),
                    "train_fraction": train_fraction,
                    "correlation_threshold_abs": corr_threshold,
                    "cointegration_significance": sig_level,
                    "entry_z": entry_z,
                    "exit_z": exit_z,
                    "stop_z": stop_z,
                    "transaction_cost_bps_per_side": transaction_cost_bps,
                    "slippage_bps_per_side": slippage_bps,
                    "initial_capital_inr": int(initial_capital),
                    "data_source": "Yahoo Finance via yfinance",
                    "synthetic_fallback": False,
                }
                st.session_state["pairlab_screen"] = {
                    "selected_tickers": selected_tickers.copy(),
                    "stock_raw": stock_raw,
                    "stock_prices": stock_prices,
                    "benchmark_prices": benchmark_raw,
                    "download_status": download_status,
                    "quality": quality,
                    "train_prices": train_prices,
                    "test_prices": test_prices,
                    "corr_matrix": corr_matrix,
                    "candidate_pairs": candidate_pairs,
                    "config": snapshot,
                    "saved_data_dir": str(saved_data_dir),
                }
                st.session_state["pairlab_analysis"] = None
            st.success("Data loaded and pair screen completed. No synthetic fallback was used.")
        except Exception as exc:
            st.error(f"Could not complete data download/screening: {exc}")
            st.info("Check that yfinance is installed and that Yahoo Finance is reachable from this computer. The app does not substitute artificial prices.")

screen = st.session_state.get("pairlab_screen")
analysis_result = st.session_state.get("pairlab_analysis")

# A result must correspond to the settings currently visible in the sidebar.
# If the user changes a setting, require a fresh screening run before analysis.
current_snapshot = {
    "stock_tickers": selected_tickers,
    "start_date": str(start_date),
    "end_date_inclusive": str(end_date),
    "train_fraction": train_fraction,
    "correlation_threshold_abs": corr_threshold,
    "cointegration_significance": sig_level,
    "entry_z": entry_z,
    "exit_z": exit_z,
    "stop_z": stop_z,
    "transaction_cost_bps_per_side": transaction_cost_bps,
    "slippage_bps_per_side": slippage_bps,
    "initial_capital_inr": int(initial_capital),
}
screen_config_is_current = bool(screen is not None) and all(
    screen["config"].get(key) == value for key, value in current_snapshot.items()
)
if screen is not None and not screen_config_is_current:
    st.warning("Your sidebar settings differ from the last data-screening run. Click **Fetch data & screen pairs** again to refresh the candidate list and create a reproducible run with the current parameters.")

if screen is None:
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Research pipeline")
        st.markdown(
            "**Configure → Fetch → Correlate → Select pair → Cointegration → OLS → Backtest → Compare**\n\n"
            "The full 14-stock universe produces up to 91 unique candidate pairs; choose fewer stocks to narrow the search. "
            "Use the left sidebar to configure the experiment, then click **Fetch data & screen pairs**."
        )
    with right:
        st.subheader("Built for transparent research")
        st.markdown(
            "- Training-only screening and parameter estimation\n"
            "- Formal Engle–Granger cointegration test\n"
            "- Frozen OLS hedge ratio and spread normalization\n"
            "- Out-of-sample simulation with cost assumptions\n"
            "- Comparison against NIFTY 50, SENSEX and NIFTY BANK"
        )
    st.stop()

# ---------------- Screening view ----------------
show_step("01–03", "Data quality & candidate pairs", "Pearson correlation is based on daily log returns from the training window only.")
train = screen["train_prices"]
test = screen["test_prices"]
pairs = screen["candidate_pairs"]
corr_matrix = screen["corr_matrix"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Stocks selected", len(screen["selected_tickers"]))
m2.metric("Aligned daily observations", f"{len(screen['stock_prices']):,}")
m3.metric("Training / test", f"{len(train):,} / {len(test):,}")
m4.metric("Pairs passing correlation", f"{int(pairs['Passes filter'].sum())} / {len(pairs)}")

if len(screen["stock_prices"]) < 252:
    st.warning("Fewer than 252 common daily observations remain. Cointegration and backtest statistics may be unstable; a longer history is preferable.")
if screen["quality"]["rows_removed_for_alignment"] > 0:
    st.caption(
        f"Aligned on common dates without forward-filling: removed {screen['quality']['rows_removed_for_alignment']} rows where at least one selected stock had no close. "
        f"Common range: {screen['quality']['date_start']} to {screen['quality']['date_end']}."
    )

with st.expander("Download status and data-quality details", expanded=False):
    status_df = pd.DataFrame([{"Ticker": t, "Status": status} for t, status in screen["download_status"].items()])
    st.dataframe(status_df, use_container_width=True, hide_index=True)
    st.json(screen["quality"])
    st.caption(f"Local copy saved to: {screen['saved_data_dir']}")
    st.download_button("Download selected close prices (CSV)", csv_bytes(screen["stock_prices"]), file_name="selected_bank_adjusted_close.csv", mime="text/csv")
    if not screen["benchmark_prices"].empty:
        st.download_button("Download benchmark closes (CSV)", csv_bytes(screen["benchmark_prices"]), file_name="benchmark_index_close.csv", mime="text/csv")

st.markdown("### Pearson correlation matrix")
heat = go.Figure(data=go.Heatmap(
    z=corr_matrix.values,
    x=[str(x).replace(".NS", "") for x in corr_matrix.columns],
    y=[str(x).replace(".NS", "") for x in corr_matrix.index],
    zmin=-1,
    zmax=1,
    colorscale="RdBu",
    reversescale=True,
    text=np.round(corr_matrix.values, 2),
    texttemplate="%{text:.2f}",
    colorbar=dict(title="Pearson r"),
    hovertemplate="%{y} vs %{x}<br>r = %{z:.4f}<extra></extra>",
))
heat.update_layout(title="Training-period return correlations", xaxis_title="Stock", yaxis_title="Stock")
st.plotly_chart(fig_style(heat, 450), use_container_width=True)

st.markdown("### Candidate-pair table")
st.caption("Pairs are ranked by absolute Pearson correlation. Correlation is only a pre-filter; it does not establish cointegration.")
st.dataframe(
    pairs,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Pearson correlation": st.column_config.NumberColumn(format="%.4f"),
        "Absolute correlation": st.column_config.NumberColumn(format="%.4f"),
        "Passes filter": st.column_config.CheckboxColumn(),
    },
)
st.download_button("Download candidate-pair table", csv_bytes(pairs, index=False), file_name="candidate_pairs.csv", mime="text/csv")
st.download_button("Download correlation matrix", csv_bytes(corr_matrix), file_name="training_return_correlation.csv", mime="text/csv")

# Optional diagnostic scan: tests the correlation-qualified shortlist (or every
# pair if none passed the correlation pre-filter), but never auto-selects a pair.
scan_col, scan_help_col = st.columns([1, 2])
with scan_col:
    scan_coint_clicked = st.button(
        "Scan cointegration for candidate pairs",
        key="pairlab_scan_coint_button",
        use_container_width=True,
        disabled=not screen_config_is_current,
    )
with scan_help_col:
    st.caption(
        "Optional diagnostic: run Engle–Granger on the candidate shortlist in the training window. "
        "This does not automatically select or backtest a pair."
    )

if scan_coint_clicked:
    shortlist = pairs[pairs["Passes filter"]].copy()
    if shortlist.empty:
        shortlist = pairs.copy()
    scan_rows = []
    with st.spinner(f"Running cointegration tests for {len(shortlist)} candidate pair(s)..."):
        for _, candidate in shortlist.iterrows():
            a = candidate["Stock A"]
            b = candidate["Stock B"]
            row = {
                "Pair": candidate["Pair"],
                "Pearson correlation": float(candidate["Pearson correlation"]),
                "Stock A": a,
                "Stock B": b,
                "Cointegration statistic": np.nan,
                "p-value": np.nan,
                "5% critical value": np.nan,
                "OLS beta": np.nan,
                "R²": np.nan,
                "Passes selected level": False,
                "Status": "Error",
            }
            try:
                diagnostic = analyze_cointegration(train, a, b, sig_level)
                row.update({
                    "Cointegration statistic": diagnostic["coint_stat"],
                    "p-value": diagnostic["coint_pvalue"],
                    "5% critical value": diagnostic["coint_critical_values"]["5%"],
                    "OLS beta": diagnostic["beta"],
                    "R²": diagnostic["r_squared"],
                    "Passes selected level": diagnostic["passes_cointegration"],
                    "Status": "PASS" if diagnostic["passes_cointegration"] else "FAIL",
                })
            except Exception as exc:
                row["Status"] = f"ERROR: {type(exc).__name__}: {exc}"
            scan_rows.append(row)
    scan_df = pd.DataFrame(scan_rows)
    if not scan_df.empty:
        scan_df = scan_df.sort_values("p-value", ascending=True, na_position="last").reset_index(drop=True)
    st.session_state["pairlab_coint_scan"] = {
        "config": dict(screen["config"]),
        "significance": sig_level,
        "table": scan_df,
        "scanned_count": len(shortlist),
        "correlation_filtered": bool(pairs["Passes filter"].any()),
    }

scan_state = st.session_state.get("pairlab_coint_scan")
if scan_state is not None and screen_config_is_current:
    st.markdown("### Cointegration scan · diagnostic")
    scan_table = scan_state["table"]
    pass_count = int(scan_table["Passes selected level"].fillna(False).sum()) if not scan_table.empty else 0
    s1, s2, s3 = st.columns(3)
    s1.metric("Pairs tested", scan_state["scanned_count"])
    s2.metric("Pass at selected level", f"{pass_count} / {len(scan_table)}")
    s3.metric("Significance level", f"{scan_state['significance']:.0%}")
    st.dataframe(
        scan_table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Pearson correlation": st.column_config.NumberColumn(format="%.4f"),
            "Cointegration statistic": st.column_config.NumberColumn(format="%.4f"),
            "p-value": st.column_config.NumberColumn(format="%.5g"),
            "5% critical value": st.column_config.NumberColumn(format="%.4f"),
            "OLS beta": st.column_config.NumberColumn(format="%.4f"),
            "R²": st.column_config.NumberColumn(format="%.4f"),
            "Passes selected level": st.column_config.CheckboxColumn(),
        },
    )
    st.download_button(
        "Download cointegration scan (CSV)",
        csv_bytes(scan_table, index=False),
        file_name="candidate_cointegration_scan.csv",
        mime="text/csv",
    )
    if pass_count == 0:
        st.info(
            "No tested candidate passed the selected Engle–Granger threshold in this formation sample. "
            "That can be a valid result. Do not raise the p-value threshold just to force a pass; "
            "try a different economically motivated stock selection or date window, then rerun and report the new experiment transparently."
        )
    else:
        st.success(
            f"{pass_count} candidate(s) passed the selected cointegration threshold. "
            "Review the diagnostics and choose a pair manually below; the lowest p-value is not automatically the best trading strategy."
        )
    st.caption(
        "These are multiple tests on the same formation sample; low p-values can occur by chance. "
        "Passing cointegration is evidence of a historical relationship, not a guarantee of out-of-sample profitability."
    )

passed_pairs = pairs[pairs["Passes filter"]].copy()
if passed_pairs.empty:
    st.warning("No pair passed the current correlation cutoff. You can still inspect a pair below, but it will be outside the configured pre-filter.")
    selection_table = pairs
else:
    selection_table = passed_pairs
pair_lookup = {
    row["Pair"]: (row["Stock A"], row["Stock B"])
    for _, row in selection_table.iterrows()
}

st.divider()
show_step("04", "Choose a candidate pair", "Cointegration is tested only after you choose a pair.")
selected_pair_label = st.selectbox(
    "Candidate pair",
    options=list(pair_lookup.keys()),
    help="Candidates passing the correlation cutoff appear first. If none pass, all selected-stock pairs remain inspectable.",
    key="pairlab_pair_select",
)
col_run, col_help = st.columns([1, 2])
with col_run:
    analyze_clicked = st.button("Analyze selected pair", type="primary", use_container_width=True, disabled=not screen_config_is_current)
with col_help:
    st.caption("The cointegration test and OLS fit use training data only. The backtest uses the later test window.")

if analyze_clicked:
    # Do not keep displaying an older pair's backtest if the new analysis fails.
    st.session_state["pairlab_analysis"] = None
    a, b = pair_lookup[selected_pair_label]
    try:
        with st.spinner(f"Testing cointegration and evaluating {selected_pair_label}..."):
            model = analyze_cointegration(train, a, b, sig_level)
            result = {"analysis": model, "signals": None, "daily": None, "trades": None, "metrics": None, "curves": None, "comparison": None, "run_dir": None}
            if model["passes_cointegration"]:
                signals = make_test_signal(test, model)
                daily, trades, metrics = backtest_pair(
                    test_prices=test,
                    signal_df=signals,
                    stock_a=a,
                    stock_b=b,
                    beta=model["beta"],
                    entry_z=entry_z,
                    exit_z=exit_z,
                    stop_z=stop_z,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    initial_capital=float(initial_capital),
                )
                curves, comparison = benchmark_comparison(screen["benchmark_prices"], test.index, daily)
                model_for_save = {k: v for k, v in model.items() if k not in {"train_spread", "ols_model"}}
                run_config = dict(screen["config"])
                run_config["selected_pair"] = [a, b]
                run_dir = save_run_outputs(
                    ROOT,
                    screen["stock_prices"], screen["benchmark_prices"], corr_matrix, pairs,
                    model_for_save, daily, trades, comparison, run_config,
                )
                curves.to_csv(Path(run_dir) / "benchmark_normalized_equity_curves.csv")
                signals.to_csv(Path(run_dir) / "test_spread_zscore.csv")
                (Path(run_dir) / "split_dates.json").write_text(json.dumps({
                    "training_start": str(train.index.min().date()),
                    "training_end": str(train.index.max().date()),
                    "test_start": str(test.index.min().date()),
                    "test_end": str(test.index.max().date()),
                    "training_observations": len(train),
                    "test_observations": len(test),
                }, indent=2))
                result.update({"signals": signals, "daily": daily, "trades": trades, "metrics": metrics, "curves": curves, "comparison": comparison, "run_dir": str(run_dir)})
            st.session_state["pairlab_analysis"] = result
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")

analysis_result = st.session_state.get("pairlab_analysis")
if not screen_config_is_current:
    analysis_result = None
elif analysis_result is not None and analysis_result["analysis"]["pair_label"] != selected_pair_label:
    st.info(f"The last analysis was for {analysis_result['analysis']['pair_label']}. Click **Analyze selected pair** to replace it with the currently selected pair.")
    analysis_result = None
if analysis_result is not None:
    model = analysis_result["analysis"]
    st.divider()
    show_step("05", f"Cointegration results · {model['pair_label']}", "Engle–Granger tests the null hypothesis of no cointegration.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engle–Granger statistic", num(model["coint_stat"], 4))
    c2.metric("p-value", f"{model['coint_pvalue']:.5g}")
    c3.metric("Significance level", f"{model['significance']:.0%}")
    c4.metric("Decision", "PASS" if model["passes_cointegration"] else "FAIL")
    critical_df = pd.DataFrame([{"Level": k, "Critical value": v} for k, v in model["coint_critical_values"].items()])
    st.dataframe(critical_df, hide_index=True, use_container_width=True)
    st.caption("H₀: no cointegration. A p-value below the selected level is evidence of cointegration, not proof of future profitability.")

    diag_download = {k: v for k, v in model.items() if k not in {"train_spread", "ols_model"}}
    st.download_button("Download pair diagnostics (JSON)", json.dumps(json_safe(diag_download), indent=2, default=str).encode("utf-8"), file_name="pair_diagnostics.json", mime="application/json")

    if not model["passes_cointegration"]:
        st.error("This pair did not pass the selected cointegration threshold. PairLab has not run a trading backtest for it. Select another candidate or return to screening; avoid repeatedly changing the threshold just to obtain a passing pair.")
        st.stop()

    st.divider()
    show_step("06", "OLS model & spread diagnostics", "The displayed model is fitted on the formation period, then frozen for the test period.")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Intercept α", num(model["alpha"], 5))
    k2.metric("Hedge coefficient β", num(model["beta"], 4))
    k3.metric("R²", pct(model["r_squared"]))
    k4.metric("SE(β)", num(model["beta_se"], 4))
    k5.metric("Half-life (diagnostic)", f"{model['half_life_days']:.1f} days" if np.isfinite(model["half_life_days"]) else "Undefined")

    ci_left, ci_right, _ = st.columns([1, 1, 1])
    with ci_left:
        st.markdown("**OLS coefficient test**")
        st.write(f"t-statistic for β = {num(model['beta_tstat'], 4)}")
        st.write(f"p-value for β = {model['beta_pvalue']:.5g}")
    with ci_right:
        st.markdown("**95% confidence interval for β**")
        st.write(f"({model['beta_ci_low']:.4f}, {model['beta_ci_high']:.4f})")
    st.info(
        "Interpretation: β is the estimated coefficient in log(P_A) = α + β·log(P_B) + ε. "
        "It is used to construct the spread; it should not be interpreted as a causal effect. "
        "The backtest normalizes the signed beta-based spread weights to one unit of gross exposure, so this is an approximate hedge rather than a guarantee of market neutrality."
    )

    # OLS relationship chart.
    train_log_a = np.log(train[model["stock_a"]])
    train_log_b = np.log(train[model["stock_b"]])
    xvals = np.linspace(float(train_log_b.min()), float(train_log_b.max()), 100)
    ols_fig = go.Figure()
    ols_fig.add_trace(go.Scatter(x=train_log_b, y=train_log_a, mode="markers", name="Training observations", marker=dict(size=5, opacity=0.55)))
    ols_fig.add_trace(go.Scatter(x=xvals, y=model["alpha"] + model["beta"] * xvals, mode="lines", name="OLS fit", line=dict(width=3)))
    ols_fig.update_layout(title="OLS relationship on training log prices", xaxis_title=f"log({model['stock_b'].replace('.NS', '')})", yaxis_title=f"log({model['stock_a'].replace('.NS', '')})")

    train_spread = model["train_spread"]
    spread_fig = go.Figure()
    spread_fig.add_trace(go.Scatter(x=train_spread.index, y=train_spread, name="Training residual spread", mode="lines"))
    spread_fig.add_hline(y=model["spread_mean"], line_dash="dash", annotation_text="Training mean")
    spread_fig.update_layout(title="Training residual spread", xaxis_title="Date", yaxis_title="OLS residual")

    chart_a, chart_b = st.columns(2)
    with chart_a:
        st.plotly_chart(fig_style(ols_fig), use_container_width=True)
    with chart_b:
        st.plotly_chart(fig_style(spread_fig), use_container_width=True)

    with st.expander("Full OLS regression summary"):
        st.code(model["ols_model"].summary().as_text())

    st.divider()
    show_step("07", "Out-of-sample backtest & benchmark comparison", "Signals are calculated at the close; a signal at t first earns the following close-to-close return. Costs are charged on entries/exits.")
    metrics = analysis_result["metrics"]
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Net test return", pct(metrics["total_return"]), help="Compounded return after configured costs and slippage assumptions.")
    r2.metric("Annualized Sharpe", num(metrics["sharpe_ratio"], 2), help="Daily risk-free rate assumed to be zero.")
    r3.metric("Max drawdown", pct(metrics["max_drawdown"]))
    r4.metric("Closed trades", str(metrics["n_closed_trades"]))
    r5.metric("Win rate", pct(metrics["win_rate"]))

    r6, r7, r8, r9 = st.columns(4)
    r6.metric("Annualized return", pct(metrics["annualized_return"]))
    r7.metric("Annualized volatility", pct(metrics["annualized_volatility"]))
    r8.metric("Avg. trade return", pct(metrics["average_trade_return"]))
    r9.metric("Avg. holding", f"{metrics['average_holding_sessions']:.1f} sessions" if np.isfinite(metrics["average_holding_sessions"]) else "—")
    pf = metrics["profit_factor"]
    st.caption(f"Profit factor: {('∞' if np.isinf(pf) else num(pf, 2))} · Test observations: {metrics['observations']} · Open position at test end: {metrics['open_position_at_end']}")

    curves = analysis_result["curves"]
    curves_fig = go.Figure()
    for col in curves.columns:
        curves_fig.add_trace(go.Scatter(x=curves.index, y=curves[col], mode="lines", name=col, line=dict(width=2.6 if col == "PairLab strategy (net)" else 1.7)))
    curves_fig.update_layout(title="Out-of-sample cumulative performance (all series rebased to 100)", xaxis_title="Date", yaxis_title="Growth of 100")
    st.plotly_chart(fig_style(curves_fig, 430), use_container_width=True)

    draw_fig = go.Figure()
    draw_fig.add_trace(go.Scatter(x=analysis_result["daily"].index, y=analysis_result["daily"]["drawdown"] * 100, fill="tozeroy", mode="lines", name="Drawdown", line=dict(width=1.8)))
    draw_fig.update_layout(title="Strategy drawdown", xaxis_title="Date", yaxis_title="Drawdown (%)")
    st.plotly_chart(fig_style(draw_fig, 300), use_container_width=True)

    comparison = analysis_result["comparison"].copy()
    st.markdown("### Performance comparison")
    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Total return": st.column_config.NumberColumn(format="percent"),
            "Annualized return": st.column_config.NumberColumn(format="percent"),
            "Annualized volatility": st.column_config.NumberColumn(format="percent"),
            "Max drawdown": st.column_config.NumberColumn(format="percent"),
            "Sharpe (rf=0)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption("Benchmarks use index close levels (price return); adjusted stock closes can include corporate-action adjustments. Comparisons are descriptive, not perfectly like-for-like total-return indices.")

    trades = analysis_result["trades"]
    st.markdown("### Trade log")
    if trades.empty:
        st.info("No entry signals were generated in the test period under these thresholds. This is a valid strategy outcome.")
    else:
        st.dataframe(
            trades,
            hide_index=True,
            use_container_width=True,
            column_config={
                "entry_z": st.column_config.NumberColumn(format="%.2f"),
                "exit_z": st.column_config.NumberColumn(format="%.2f"),
                "gross_return": st.column_config.NumberColumn(format="percent"),
                "transaction_cost_and_slippage": st.column_config.NumberColumn(format="percent"),
                "net_return": st.column_config.NumberColumn(format="percent"),
            },
        )
    daily = analysis_result["daily"]
    with st.expander("Daily backtest ledger", expanded=False):
        st.dataframe(daily, use_container_width=True)

    st.markdown("### Export this experiment")
    exp1, exp2, exp3, exp4 = st.columns(4)
    with exp1:
        st.download_button("Trade log CSV", csv_bytes(trades, index=False), file_name="trade_log.csv", mime="text/csv", use_container_width=True)
    with exp2:
        st.download_button("Daily ledger CSV", csv_bytes(daily), file_name="daily_backtest.csv", mime="text/csv", use_container_width=True)
    with exp3:
        st.download_button("Performance CSV", csv_bytes(comparison, index=False), file_name="performance_comparison.csv", mime="text/csv", use_container_width=True)
    with exp4:
        st.download_button("Test signals CSV", csv_bytes(analysis_result["signals"]), file_name="test_spread_zscore.csv", mime="text/csv", use_container_width=True)
    st.caption(f"Experiment outputs saved locally to: {analysis_result['run_dir']}")
    if metrics["open_position_at_end"] != 0:
        st.warning("A position remained open at the end of the test window. Its mark-to-market performance is included in the equity curve; the trade log labels it as open rather than a completed round trip.")

    st.markdown("---")
    st.caption("PairLab is an educational research tool. Statistical significance does not imply future profitability. The current model uses a single formation/test split, a fixed OLS hedge ratio, approximate normalized exposure weights, daily closes, and modeled costs.")
