Script

Presentation script — Time Series Analysis & Pairs Trading

Person 1 — Slides 1–6: Foundations
Slide 1 — Introduction
"Good morning, everyone. Our project is on Time Series Analysis and Pairs Trading. We study how econometric tools can help identify long-run relationships between financial assets and potentially use them to construct trading strategies. Our empirical example uses ICICI Bank and Axis Bank."
Slides 2–3 — Time series and financial data
"A time series is simply data observed sequentially over time. Unlike cross-sectional data, the order of observations matters because today's value may depend on previous values.
For financial data, we work with log prices and log returns. Log returns are useful because they are scale-independent and can be added across time periods."
Slide 4 — Stationarity
"Stationarity is one of the most important concepts in this project. A weakly stationary series has a constant mean, constant finite variance, and autocovariance that depends only on the time lag, not on the date.
This matters because many statistical models rely on stable properties over time. Without stationarity, relationships estimated from historical data can be misleading."
Slide 5 — AR models
"An autoregressive model predicts the current value using its past values. In an AR(1) model, the current observation depends on the previous observation and a random error.
The coefficient determines persistence. If its absolute value is less than one, the AR(1) process is stationary."
Slide 6 — ADF test
"The Augmented Dickey–Fuller test helps us test for a unit root. Its null hypothesis is that the series has a unit root and is non-stationary. If we reject this hypothesis, we have evidence that the series is stationary around the included deterministic terms."


Person 2 — Slides 7–12: Cointegration and strategy design
Slide 7 — Pairs trading
"Pairs trading is a relative-value strategy. Instead of predicting whether the entire market will rise or fall, we look for two related assets whose prices temporarily move away from their long-run relationship.
When one becomes relatively expensive, we short it and buy the other. We reverse the positions when the spread becomes unusually low."
Slide 8 — Engle–Granger procedure
"Cointegration is different from ordinary correlation. Two price series can each be non-stationary but still have a linear combination that is stationary.
The Engle–Granger procedure has two steps: first, estimate the long-run relationship using OLS; second, test whether the residuals are stationary using an ADF-type test."
Slide 9 — Research pipeline
"Our PairLab pipeline has five stages: data preparation, chronological splitting, correlation screening, cointegration testing, and out-of-sample validation.
The key principle is avoiding look-ahead bias. We estimate parameters using historical training data and then freeze them before testing on future observations."
Slide 10 — Data preparation
"We use adjusted stock prices and align the trading dates through a strict inner join. We avoid forward-filling missing observations because that could create artificial zero returns.
We also use an 80–20 chronological train-test split rather than random splitting, since time-series data must preserve temporal order."
Slide 11 — Correlation versus cointegration
"We first use return correlation as a quick screening tool. This identifies stocks that tend to move together in the short term.
Then we test cointegration on log-price levels. High return correlation alone does not establish a stable long-run equilibrium. That distinction is central to our strategy."
Slide 12 — Trading rules
"Once the model is estimated, we calculate a z-score using the training-period mean and standard deviation of the spread.
We use entry, exit, and stop-loss thresholds. These different thresholds create hysteresis: they prevent the strategy from repeatedly entering and exiting around a single boundary."


Person 3 — Slides 13–18: Portfolio construction and empirical setup
Slide 13 — Portfolio weights and P&L
"We convert the estimated hedge ratio into normalized portfolio weights so that total gross exposure equals one.
We calculate returns using the previous day's trading signal, and deduct transaction costs and slippage. This helps make the backtest more realistic and prevents look-ahead bias."
Slide 14 — Selected banking pair
"For our empirical study, we selected ICICI Bank and Axis Bank. Both are major private-sector banks exposed to similar macroeconomic factors, such as interest rates, liquidity conditions, and credit growth.
This makes them a reasonable pair to investigate for a possible long-run relationship."
Slide 15 — Configuration
"We use daily data from January 2020 to November 2026. The first 80 percent is used for model formation, while the remaining 20 percent is reserved for out-of-sample testing.
We also specify the correlation cutoff and cointegration significance level before evaluating the strategy."
Slide 16 — Cointegration results
"The Engle–Granger test gives a test statistic of minus 3.546 and a MacKinnon p-value of 0.0285.
Since the p-value is below 0.05, we reject the null hypothesis of no cointegration at the five-percent significance level. This provides evidence of a stationary long-run relationship in the formation sample."
Slide 17 — OLS model
"Our fitted relationship is log ICICI price equals minus 1.74963 plus 1.2524 times log Axis price, plus the residual.
The estimated beta is 1.2524, and the in-sample R-squared is approximately 91.97 percent. We also estimate a spread half-life of about 43.5 days."
Slide 18 — Visual diagnostics
"This slide visualizes the OLS relationship and the resulting spread. The left side shows how closely the fitted relationship follows the log prices. The right side shows the residual spread, which is the series we use for our mean-reversion strategy."


Person 4 — Slides 19–25: Backtest, interpretation and conclusion
Slide 19 — Trading configuration
"We use an entry threshold of 1.25 standard deviations, an exit threshold of 0.90, and a stop-loss threshold of 2.50.
The exit threshold is deliberately different from zero. This allows us to capture convergence without waiting for the spread to return completely to its mean."
Slide 20 — Equity curve
"This slide shows the cumulative out-of-sample performance of the strategy over 340 trading sessions. It gives us a visual picture of how the portfolio evolved during the test period."
Slide 21 — Performance dashboard
"Here we summarize the strategy's performance using metrics such as return, volatility, Sharpe ratio, and maximum drawdown. These help us assess both profitability and risk rather than looking at returns alone."
Slide 22 — Benchmark comparison
"We compare the strategy against NIFTY 50, SENSEX, and NIFTY BANK. The strategy generated a net return of 1.49 percent and showed lower volatility and drawdown than the benchmarks in this test period."
Slide 23 — Interpretation
"Our results provide evidence of cointegration and positive out-of-sample convergence. However, the strategy completed only four trades. That is too small a sample to claim that its observed performance is statistically robust."
Slide 24 — Limitations and extensions
"There are several limitations. The hedge ratio is fixed, structural breaks can invalidate historical relationships, and testing many pairs increases the probability of false discoveries.
Possible improvements include using Kalman filters for dynamic hedge ratios, structural-break cointegration tests, and multiple-testing corrections."
Slide 25 — Conclusion
"To conclude, our project demonstrates how time-series econometrics can be used to investigate relative-value trading opportunities.
The key lesson is that correlation does not imply cointegration, and historical cointegration does not guarantee future profits. A disciplined strategy must combine econometric testing, realistic execution assumptions, and careful out-of-sample validation.
Thank you."

