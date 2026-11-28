# PairLab: Banking Pairs Trading — Research Methodology Note

## Objective

PairLab is an interactive workbench for evaluating whether a selected pair of Indian banking equities exhibits a stable statistical relationship and whether a simple mean-reversion rule performed plausibly in a later out-of-sample period.

## Pre-specified research flow

1. Select two to fourteen names from a configured NIFTY Bank constituent snapshot.
2. Download daily auto-adjusted closing prices through yfinance, retain close values, validate coverage, and align on common dates.
3. Split dates chronologically into a formation period and a later test period.
4. Calculate Pearson correlation on training-period daily log returns and use it as a configurable pre-filter.
5. Let the user choose a candidate; run the Engle–Granger cointegration test on the training-period log price levels.
6. If the pair passes the chosen significance threshold, display the first-stage OLS model and freeze the hedge coefficient and training residual normalization.
7. Calculate test-period z-scores, generate close-based signals, apply a one-period position lag to returns, charge configured costs and compare the result with index benchmarks.

## Econometric specifications

OLS first-stage model:

\[
\log(P_{A,t})=\alpha+\beta\log(P_{B,t})+\epsilon_t.
\]

Residual spread:

\[
S_t=\log(P_{A,t})-\hat\alpha-\hat\beta\log(P_{B,t}).
\]

Out-of-sample standardization using training parameters:

\[
Z_t=(S_t-\bar S_{train})/s_{S,train}.
\]

The Engle–Granger null is no cointegration. A low p-value is evidence against that null for the formation sample; it is not a probability that a pair will be profitable.

## Backtest accounting

The target position uses the z-score observed at a close. Target position at day \(t-1\), not the new target at \(t\), is used to earn the return ending on day \(t\). Cost and slippage assumptions are charged on position changes. This avoids using the already-observed closing return to earn P&L from a signal that was not available until that close.

The beta-based leg weights are normalized by gross absolute exposure for a simple comparative return series. This is intentionally a modeling approximation, not a complete portfolio financing, margin, borrow-cost or short-sale implementation.

## Evaluation

The dashboard presents net cumulative return, annualized return/volatility, Sharpe ratio (risk-free rate set to zero), maximum drawdown, trade count, win rate and holding duration. The comparison panel includes NIFTY 50, BSE SENSEX and NIFTY BANK when their Yahoo Finance series are available over the test period.

## Data and interpretation caveats

- The configured list is a constituent snapshot, not historical point-in-time index membership.
- Stocks use auto-adjusted Close values; index benchmarks use index close levels, so total-return treatment is not identical.
- The use of a single train/test split means pair selection can still be affected by data-snooping risk.
- Daily-close data do not represent actual quote-level fills or market impact.
- A statistically cointegrated pair may fail to mean-revert out of sample; a backtest may lose money after costs.

No numerical performance result is reported in this note without a user-run dashboard experiment on downloaded market data.
