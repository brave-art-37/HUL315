# Start Here — PairLab

## Launch the dashboard on Windows

1. Extract the ZIP.
2. Open the extracted `pairs-trading` folder in VS Code.
3. Open **Terminal → New Terminal**.
4. Run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

5. Open the local URL printed by Streamlit, usually `http://localhost:8501`.

If PowerShell blocks virtual-environment activation, you can run the install and dashboard commands with the interpreter inside `.venv` directly, or use Command Prompt and `.venv\Scripts\activate.bat`.

## First experiment

- PairLab now selects all 14 configured NIFTY Bank stocks by default. This creates up to 91 possible pairs; deselect stocks in the sidebar to narrow the search (2–14 are allowed).
- Select the date range and model parameters.
- Click **Fetch data & screen pairs**.
- Review the correlation heatmap and candidate table.
- Choose a pair and click **Analyze selected pair**.
- If it passes the Engle–Granger cointegration test, review OLS, spread/z-score diagnostics, out-of-sample metrics and benchmark comparison.
- Download the trade log, daily ledger and comparison CSVs.

## If data download fails

Run:

```powershell
python check_yfinance.py
```

The dashboard does not fall back to fabricated data. If Yahoo Finance returns no usable data, send the full terminal/app error to the developer and check internet connectivity, ticker availability and package installation.

## Important

This is a research simulation, not a live-trading bot. The backtest uses daily adjusted closing prices, a frozen training-period model, lagged positions, and user-configurable cost/slippage assumptions. It does not model real order-book fills, short-sale availability, borrow fees or market impact.
