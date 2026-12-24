# Options modules

- `black_scholes.py` contains Black–Scholes pricing and implied-volatility functions.
- `kou/estimation.py` estimates Kou parameters from underlying log returns, either once or over rolling windows.
- `kou/pricing.py` calculates European Kou call and put values with the deterministic Hh series, using Fourier integration when extreme jump parameters make the series unstable.
- `heston/estimation.py` fits Heston parameters from historical log returns.
- `heston/forecast.py` computes expected variance and constructs daily backtests.
- `heston/pricing.py` prices European options by Fourier integration.
- Model parameter estimation and pricing stay in their model folders. General ML training and walk-forward evaluation stay in `ml/`.

## Kou forecasts

With a 30-day window and a 7-day horizon, a forecast at day 100 uses the fit for days 71–100. The target is the fit for days 78–107. Both use 30 days. They share 23 days, so always compare against carrying the day 100 estimate forward.

The estimator tries two starting points and keeps the converged fit with the best likelihood. The optimizer gets the likelihood and all six derivatives in one pass. The last three sets of rolling fits are cached in memory by return values, annualization, window and step. Changing only ML settings can reuse them. Fitting limits are reported across all windows. Try different return intervals on the same saved data. Coarse intervals weaken the assumption of at most one jump per bar.

The five pricing parameters enter ML. Drift is estimated but excluded from forecasting. Each prediction uses only the five values at the forecast date. Training still uses all eligible historical rows.

**Historical holdout** shows the last backtest prediction. **Latest saved price** refits the ML model on all completed examples and prices from the last saved bar.

The calculator treats the forecasted rolling estimate at expiry as constant throughout the option lifetime. It also assumes historical jump parameters apply under risk-neutral pricing. Parameter errors alone cannot validate either assumption.

## Heston estimates

Choose **Machine learning → Crypto → Heston**. Use **Rolling** for a fixed number of trailing days or **Expanding** to start with that many days and retain all subsequent history. Estimates update once per day at the clock time of the last saved close. Only origins with a complete future outcome enter the backtest.

Each block sums squared log returns and multiplies by the number of blocks per year. The last block gives the initial variance proxy. The mean of block variance estimates θ. For κ we fit A exp(−κt) by least squares to positive-lag autocorrelations, using the full window mean and variance for normalization. Time t is in years. The free amplitude A allows the fitted curve to start below or above one at zero. It does not change the Heston dynamics. We use the new κ and the observed block variance dispersion to estimate ξ. Correlating block returns with variance surprises approximates ρ. Invalid fits are skipped and recorded in the table.

The maximum lag defaults to 72 hours and is capped at half the available history. Each fit needs at least three positive lags. The chart compares the measured correlations and fitted decay for the historical forecast date. Its RMSE measures deviations from the curve. Allowing a free amplitude does not correct all measurement noise, particularly in the dispersion used for ξ.

The variance half-life in days is 365 × ln(2) / κ. Divide the history length by that number to see how many estimated half-lives it covers. A half-life close to the block length may reflect measurement noise. Try changing the block length while keeping the same historical window.

The chart compares total variance over the forecast horizon against the sum of subsequent squared log returns. Persistence holds the last block rate constant. Optional regressors use the five historical estimates and train once before the test period.

**Options → Heston** offers manual inputs, historical estimates or an ML forecast. The historical price assumes a zero variance risk premium. The regressors forecast accumulated variance for evaluation only.

Choose **Heston target → Parameter estimates** to forecast the five estimates at the selected horizon, using only the five current estimates. Each score compares a prediction with the later historical fit. The later variance is a forecast of the future state. Under **Options → Heston → ML forecast**, the calculator keeps the pricing date’s variance and uses the four structural forecasts for the entire option lifetime. It also shows the historical price for the same contract.
