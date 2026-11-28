# PairLab dashboard conversion — changes

- Added `app.py`, a Streamlit dashboard with a fixed configured NIFTY Bank 14-stock universe and up to 14 selected tickers (all 14 selected by default).
- Added a user-driven workflow: fetch prices → return correlation heatmap/candidate table → user selects a pair → formal Engle–Granger test → OLS diagnostics → out-of-sample backtest → NIFTY 50 / SENSEX / NIFTY BANK comparison.
- Added `src/pairlab_engine.py` for real-data download, data alignment, correlation screening, Engle–Granger testing, OLS diagnostics, z-score signals, transaction-cost-aware P&L, benchmark comparisons and run exports.
- Added a Streamlit theme, run config snapshots, CSV/JSON exports and output persistence.
- Updated the README, research note, and notebook to document the dashboard workflow and limitations.
- Disabled synthetic fallback by default in the retained command-line pipeline; the dashboard has no synthetic fallback.
- Added unit tests for PairLab calculations. Local validation: `python -m compileall` completed and **24 pytest tests passed**.
- The Streamlit interface was not launched in the build container because Streamlit/yfinance could not be installed there (network package index DNS was unavailable); install the listed requirements on the user's machine before launch.


## 2026-10-18 — Candidate cointegration diagnostic scan

- Added an optional button to run Engle–Granger tests across the correlation-qualified shortlist (or all selected-stock pairs if none pass the correlation filter).
- Results are sorted by p-value and display the test statistic, p-value, 5% critical value, OLS beta, R-squared, and pass/fail at the configured significance level.
- The scan does not automatically select a pair or run a backtest. It warns about multiple-testing risk and reports when no pair passes.


## 2026-10-18 — Expanded selected universe

- Raised the dashboard selection limit from 5 to all 14 configured NIFTY Bank stocks.
- Defaulted the first experiment to all 14 stocks so the initial correlation screen can examine up to 91 unique pairs. Users can deselect stocks to narrow the search.
- Added a sidebar counter showing the number of possible pairs before filtering.
- Updated quick-start, README, and report text.
- Validation after this UI change: Python compilation passed and all 25 pytest tests passed.
