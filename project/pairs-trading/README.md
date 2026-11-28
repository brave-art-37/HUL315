# PairLab — Interactive Statistical Arbitrage Research

**PairLab** is a Streamlit research workbench for exploring mean-reversion pairs among a configured snapshot of 14 NIFTY Bank stocks. The user chooses 2–14 stocks, fetches daily closing-price data, screens candidate pairs by return correlation, selects a pair, runs an Engle–Granger cointegration test, inspects the OLS relationship, and evaluates a simple out-of-sample pairs strategy against NIFTY 50, BSE SENSEX and NIFTY BANK.

> **Research disclaimer.** PairLab is an educational backtesting and econometrics tool, not investment advice or a live execution system. A cointegration result does not guarantee future mean reversion or profitability. The dashboard uses Yahoo Finance data through the third-party `yfinance` package. No synthetic-data fallback is used; if a download fails, the app reports an error instead of inventing prices.

## Run the dashboard

From the extracted `pairs-trading` project folder:

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (typically `http://localhost:8501`) to open in your browser.

If the market-data fetch fails, test Yahoo Finance connectivity with:

```bash
python check_yfinance.py
```

## User workflow

1. **Configure the experiment.** Choose 2–14 stocks from the in-app banking universe (up to 91 pairs when all 14 are selected); set inclusive start/end dates, the training fraction, return-correlation cut-off, cointegration significance, z-score entry/exit/stop thresholds, transaction costs, slippage and reference capital.
2. **Fetch daily closes.** PairLab downloads daily bars with `auto_adjust=True` and retains the `Close` column. The end date selected in the UI is inclusive (the Yahoo API end argument is shifted by one day because the API's end date is exclusive). Data is aligned on common dates without forward-filling missing stock closes.
3. **Screen candidate pairs.** The Pearson heatmap and pair table are based on training-period daily log returns. Pairs passing the configured absolute-correlation cut-off appear first. An optional **Scan cointegration for candidate pairs** button summarizes Engle–Granger results for the shortlist in one table; it does not auto-select or backtest a pair.
4. **Choose a pair.** The user explicitly selects the pair to investigate; the app does not silently pick the best backtest.
5. **Run cointegration.** Engle–Granger's formal test is performed on training-period log price levels. The null is *no cointegration*. Failed pairs show diagnostics but do not proceed to a trading backtest. If every shortlisted pair fails, that is a possible empirical result—not automatically a software bug.
6. **Inspect OLS and the spread.** PairLab shows the first-stage OLS fit, coefficient standard errors, t-statistics, p-values, 95% confidence interval and R-squared. The estimated hedge coefficient and residual-spread normalization are frozen from training.
7. **Evaluate out of sample.** Closing-price signals are calculated from the frozen formation-period model. The target position decided at close *t* affects returns from the following close-to-close interval, not the already-observed return into close *t*. The dashboard shows net returns, risk metrics, trades, equity curves and benchmarks.
8. **Export and reproduce.** CSV/JSON downloads are available in the dashboard. The app also saves the retrieved close data and completed run outputs under `data/raw/` and `results/runs/`, including the run configuration.

## Configured universe and benchmarks

The built-in universe is a **configured constituent snapshot**, not a live constituent feed:

| Ticker | Company |
|---|---|
| `HDFCBANK.NS` | HDFC Bank |
| `ICICIBANK.NS` | ICICI Bank |
| `KOTAKBANK.NS` | Kotak Mahindra Bank |
| `AXISBANK.NS` | Axis Bank |
| `SBIN.NS` | State Bank of India |
| `FEDERALBNK.NS` | Federal Bank |
| `INDUSINDBK.NS` | IndusInd Bank |
| `AUBANK.NS` | AU Small Finance Bank |
| `IDFCFIRSTB.NS` | IDFC FIRST Bank |
| `BANKBARODA.NS` | Bank of Baroda |
| `CANBK.NS` | Canara Bank |
| `PNB.NS` | Punjab National Bank |
| `UNIONBANK.NS` | Union Bank of India |
| `YESBANK.NS` | Yes Bank |

NIFTY Bank is subject to periodic review/rebalancing. Verify current constituents against the [official NIFTY Bank index page](https://niftyindices.com/indices/equity/sectoral-indices/nifty-bank) before presenting the universe as current. The configured index benchmark tickers are:

- `^NSEI` — NIFTY 50
- `^BSESN` — BSE SENSEX
- `^NSEBANK` — NIFTY BANK

The indices are downloaded for the selected date range along with the chosen equities. If a benchmark is unavailable from Yahoo Finance, the strategy can still be analyzed, but that benchmark is omitted from the comparison.

## Methodology

### 1. Data split

Aligned close prices are split **chronologically** into a formation/training period and a later test period. Pair screening, OLS coefficients, cointegration testing and spread standardization use training data only.

### 2. Correlation pre-filter

For stock prices \(P_t\), calculate daily log returns:

\[
r_t = \log(P_t) - \log(P_{t-1}).
\]

Then compute Pearson correlations across training returns. The absolute-correlation threshold is only a pre-filter; correlation is not cointegration.

### 3. Engle–Granger cointegration test

For a selected pair A and B, the formal Engle–Granger test is applied to the training-period log price levels. Its null hypothesis is **no cointegration**. If the p-value is below the user's configured significance level, the pair passes the statistical gate. This is evidence of a cointegrating relationship in the formation sample, not a guarantee that the relationship persists.

### 4. OLS and residual spread

The first-stage model is

\[
\log(P_{A,t}) = \alpha + \beta\log(P_{B,t}) + \epsilon_t.
\]

The dashboard exposes \(\hat\alpha\), \(\hat\beta\), standard errors, t-statistics, p-values, a 95% confidence interval for \(\beta\), and \(R^2\). The residual spread is

\[
S_t=\log(P_{A,t})-\hat\alpha-\hat\beta\log(P_{B,t}).
\]

The training mean and standard deviation of this spread are frozen. Test z-scores are

\[
Z_t=\frac{S_t-\bar S_{train}}{s_{S,train}}.
\]

### 5. Trading rules

Default rules, all configurable from the sidebar:

| Condition | Action |
|---|---|
| \(Z_t > +Z_{entry}\) | Short the spread |
| \(Z_t < -Z_{entry}\) | Long the spread |
| \(|Z_t| < Z_{exit}\) | Close the position |
| \(|Z_t| > Z_{stop}\) | Close under the stop rule |

The spread weights use the signed OLS coefficient and are normalized so the sum of their absolute weights is one. This is a simplified beta-based spread proxy—not a guarantee of dollar neutrality, factor neutrality, or executable share quantities.

### 6. Backtest convention and costs

Only daily closes are used. A signal computed at close *t* is recorded at that time; the position held from the prior close earns the close-to-close return ending at *t*. Therefore, a new target generated at close *t* first affects the next interval. Transaction-cost and slippage assumptions are applied to changes in target exposure. This is a transparent daily research simulation, not an order-book/fill simulator. Actual bid–ask spread, market impact, short-sale availability, borrow costs, taxes and fees may differ materially.

### 7. Performance and benchmarks

PairLab reports:

- total and annualized return;
- annualized volatility and Sharpe ratio (risk-free rate assumed to be zero);
- maximum drawdown;
- number of closed trades, win rate, average trade return and holding period;
- per-trade and daily backtest ledgers;
- cumulative performance compared with NIFTY 50, SENSEX and NIFTY BANK over the same test-date index.

The benchmark indices use their downloaded index close levels (price-return index levels). The individual equities use auto-adjusted close series. Therefore, the comparison is useful but not a perfectly identical total-return methodology across all assets.

## Reproducibility and output files

- `data/raw/pairlab_bank_closes_<hash>/selected_stocks_adjusted_close.csv`
- `data/raw/pairlab_bank_closes_<hash>/benchmark_index_close.csv`
- `data/raw/pairlab_bank_closes_<hash>/download_metadata.json`
- `results/runs/<run_id>/experiment_config.json`
- `results/runs/<run_id>/pair_diagnostics.json`
- `results/runs/<run_id>/training_return_correlation.csv`
- `results/runs/<run_id>/candidate_pairs.csv`
- `results/runs/<run_id>/out_of_sample_daily_backtest.csv`
- `results/runs/<run_id>/trade_log.csv`
- `results/runs/<run_id>/performance_comparison.csv`
- `results/runs/<run_id>/benchmark_normalized_equity_curves.csv`
- `results/runs/<run_id>/test_spread_zscore.csv`
- `results/runs/<run_id>/split_dates.json`

The `data/raw/` files are saved snapshots of what the app fetched; they are not an official licensed market-data archive. Yahoo Finance may revise or restrict availability.

## Tests and optional command-line workflow

Run unit tests for pure calculations:

```bash
pytest tests/ -v
```

`main.py` remains as the original batch/CLI research pipeline. **Use `streamlit run app.py` for the user-driven PairLab workflow** described above; the dashboard uses a formal Engle–Granger test and only proceeds with the selected pair.

## Biases and limitations

- **Selection/data snooping:** testing many pairs at a fixed significance level will produce false positives by chance. PairLab shows tested pairs but Version 1 does not fully correct for multiple testing.
- **Survivorship bias:** the configured universe reflects a constituent snapshot, not historical index membership for every past date.
- **Regime instability:** cointegration and hedge ratios estimated in one formation period may break in the future.
- **Close-data limitations:** daily closes do not model bid–ask quotes, queue position, intraday fills or market impact.
- **Execution of shorts:** a simulated short leg is not automatically easy or available to execute in the Indian cash market; real implementation needs tradability, margin and regulatory checks.
- **Backtest uncertainty:** parameter changes after inspecting test results weaken the independence of the test period. Avoid repeatedly tuning thresholds to improve a particular result.

## Future extensions (not part of Version 1)

- rolling/walk-forward re-estimation;
- false-discovery-rate-adjusted cointegration screening;
- formal residual and heteroskedasticity diagnostics;
- more realistic execution and borrow-cost models;
- Kalman-filtered hedge ratios;
- ML-based trade-quality filters.

The Version 1 goal is deliberately narrower: **a reproducible, user-controlled classical econometrics workflow with transparent assumptions**.
