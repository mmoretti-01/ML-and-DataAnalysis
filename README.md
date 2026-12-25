# ML Forecasting & European Option Pricing

A project for exploring stock and crypto data, forecasting returns and realized volatility with machine learning, and calculating European option prices.

> **Work in progress:** This project is actively being developed. Features, interfaces, and model experiments may change as it grows.

## Quick start

From the project folder, install dependencies and start the local browser app:

```bash
make install
make app
```

`make app` builds the C++ shared library if needed, then starts the Streamlit app. Open the local address it prints in your browser. The app is named **No Idea** and runs on your computer. Its **Archive** page controls downloaded data; plot and ML pages use the saved archive, display their results, and do not fetch data while an analysis runs. Stop it with `Ctrl+C` in the terminal.

## Make commands

Run `make help` to list the available targets.

| Command | What it does |
| --- | --- |
| `make install` | Install packages from `requirements.txt` into the active Python environment. |
| `make cpp` | Build `cpp/libfunctions.dylib` on macOS. |
| `make app` | Build the C++ library if needed, then start the local Streamlit app. |
| `make stocks` | Build the C++ library if needed, then run the stocks entrypoint. |
| `make crypto` | Build the C++ library if needed, then analyze the saved crypto archive. |
| `make fetch-crypto` | Create or incrementally update the crypto archive from saved Archive page settings (or script defaults). |
| `make fetch-stocks` | Create or incrementally update the stock archive from saved Archive page settings (or script defaults). |
| `make options` | Run the Black-Scholes pricing and implied-volatility example. |
| `make help` | Print the list of Make targets. |

The Makefile uses `python` by default. Override it if your environment uses another command, for example `make install PYTHON=python3`.

## Browser app

The app is in `app/app.py`. Choose a plot, an ML prediction, the **Options** calculator, or **Archive**. On the Archive page, choose Stocks or Crypto, ticker(s), bar interval, and how many days to keep, then select **Save settings and update archive**. These settings are saved locally in `data/local/archive_settings.json` and used by `make fetch-stocks` and `make fetch-crypto` too. Plot and ML analyses use the saved archive without fetching data. Options offers model-value pricing with Black–Scholes, Kou or Heston, or Black–Scholes implied volatility from a market quote. Black–Scholes and Kou share the ML walk-forward pipeline. For [Heston](options/README.md#heston-estimates), compare rolling and expanding fits under Machine learning → Crypto → Heston. Option quotes are entered manually; the app does not fetch them.

For plots, the page displays the generated image. For ML, it places the final holdout benchmark and model scores first, followed by the test window, row counts, and fold-level validation results. Raw Python output is available in an expandable section.

You can start the app directly, without Make, after building the C++ library:

```bash
python -m streamlit run app/app.py
```

## Script entrypoints

The `entrypoints/main_stocks.py` and `entrypoints/main_crypto.py` files provide the same workflows through settings near the top of each file. Set `MODE` to `"plot"` or `"ml"`, then run the corresponding module:

```bash
python -m entrypoints.main_stocks
python -m entrypoints.main_crypto
```

Binance timestamps mark the end of each completed candle in UTC. For example, the one-minute candle starting at 12:00 is recorded at 12:01. Rebuild any older archive labelled by opening time before updating it.

The Archive page can create the first archive or update an existing one. Increasing the requested history (for example, 100 to 200 days) downloads the missing older span, merges it by timestamp with existing candles, and retains the most recent 200 days. Changing ticker selection or interval rebuilds the archive. `make fetch-stocks` and `make fetch-crypto` update the saved settings for their market; the Archive page is the easiest way to choose those settings.

`entrypoints/main_options.py` is a separate entrypoint for option calculations. Set its example contract values near the top, then run `python -m entrypoints.main_options` or `make options`. The `options/black_scholes/` folder contains closed-form European call and put pricing and bisection for implied volatility from a market option price. It currently uses manually entered example values; it does not fetch option-chain data. Only the stocks and crypto entrypoints need the C++ library.

Build the C++ library first with `make cpp` when using the stocks or crypto commands directly. Both entrypoints read the saved archive. Use `make fetch-stocks` and `make fetch-crypto` to update it.

### Plot settings

Set `PLOT_TYPE` and the ticker or ticker pair. Available plots include price, comparison, high and low, returns, high-low range, volatility, and rolling correlation. Stock plots compress overnight and weekend gaps; crypto plots use elapsed time and show missing hours as gaps.

Choose **Plot → Feature analysis** for a single feature, a comparison, or a feature panel below price, rolling volatility or signed volatility. **Against signed volatility** uses the ML input `past_signed_semivolatility`. It shows upside semivolatility in green when it is at least as large as downside semivolatility, and negative downside semivolatility in red otherwise. Dates are inclusive in UTC. The default is the last seven calendar dates available. Earlier candles still contribute to the first rolling values. Optional z-scores use only the displayed dates and leave the reference panel in its original units. The charts use decimal returns and volatility.

For the command line, set `PLOT_TYPE = "plot_features"` and choose `PLOT_FEATURES`, `PLOT_MODE`, `PLOT_NORMALISE` and `ML_FEATURE_WINDOW`. Set `PLOT_DATES` to a pair such as `("2026-12-21", "2026-12-22")` or leave it as `None` for the whole archive.

### Correlations

Choose **Analysis → Correlations**. **Same time** compares features at matching timestamps. **Different time** compares rows at time t with columns at t + x. Choose x in bars, independently of the lookback. A 3-bar delay on 5-minute candles means exactly 15 minutes. Both endpoints must exist inside the selected dates. The diagonal shows autocorrelation and opposite cells can differ. Rolling features may share observations when the delay is shorter than the lookback.

**Time dependence** splits history into non-overlapping blocks starting at the first displayed candle. Both endpoints of each pair must fall in the same block. The feature lookback can use earlier history. Incomplete trailing blocks and blocks with fewer than three pairs are skipped. The upper-left triangle shows the equally weighted mean correlation and the lower-right triangle shows the sample standard deviation across blocks. A constant feature in any included block makes its affected summary cells undefined.

For 1-minute BTC candles, try a 30-bar lookback, a 30-bar delay and 7-day blocks. A full week contains up to 10,050 matched pairs. Successive rolling observations can share many bars, so the pairs are dependent.

The shared lookback controls the trailing inputs. The date range controls the sample for the matrix. Every pair uses the same complete rows. Pearson uses the existing C++ correlation function with one full-sample window. Spearman applies it to average ranks. A dash marks an undefined correlation for a constant feature.

For ML feature selection, restrict the map to training dates. Compare models using both features and each one alone on later validation dates. Keep the final test period separate.

### ML settings

The entrypoints expose the target ticker, prediction task, model choices, tree depth, feature list, horizon, shared feature window, and walk-forward split settings.

- `ML_TASK`: `direction` predicts up or down, `return` predicts the percentage return over the horizon, `volatility` predicts future realized volatility, and `kou_parameters` predicts the rolling estimate at expiry. Kou fits drift and five pricing parameters from log returns. ML uses the five pricing parameters at the forecast date.
- `ML_MODELS`: select one or more algorithms. Direction supports logistic regression and a decision tree. Return, volatility, and Kou parameter prediction support linear regression and a decision tree through the shared estimator factory in `ml/models.py`.
- `ML_FEATURES`: input columns can include simple returns, rolling volatility, positive, negative, or signed past semivolatility, selected ticker correlations, and (for crypto volatility) generated HAR-RV windows such as `har_rv_1d`, `har_rv_7d`, and `har_rv_30d`.
- `ML_TEST_DAYS`, `ML_VALIDATION_FOLDS`, and `ML_FINAL_TEST_DAYS`: configure the validation blocks and final holdout. The model is refit for each block, and training labels that reach into a test period are excluded.
- `ML_KOU_ESTIMATION_WINDOW_DAYS`, `ML_KOU_ESTIMATE_STEP_DAYS`, and `ML_KOU_HORIZON_DAYS`: in `entrypoints/main_crypto.py`, set the trailing return history for each Kou fit, how often estimates are refreshed, and the number of days ahead to forecast. The horizon must be a multiple of the estimation step. The app exposes the estimation window and forecast horizon and refreshes estimates daily.
- `ML_KOU_SAMPLE_BARS` sets the number of archive bars per log return. Kou also supports `random_forest` with the selected tree depth.

The app and scripts use the same three settings classes. For example, on a one-minute BTC archive this forecasts volatility over the next hour using a 30-minute feature window.

```python
from data.market_data import MarketData
from data.providers.binance import DATA_FILE
from ml.settings import ForecastSettings, ModelSettings, ValidationSettings
from ml.train_models import train_models

market = MarketData(DATA_FILE)
forecast = ForecastSettings("BTCUSDT", "volatility", horizon=60, window=30)
validation = ValidationSettings(test_days=7, validation_folds=2, final_test_days=7)
models = ModelSettings(("decision_tree",), tree_max_depth=3)
results = train_models(market, forecast, validation, models)
```

The horizon and shared feature window count bars. Validation periods, HAR windows and Kou estimation windows count calendar days. To inspect the training data separately, call `prepare_dataset(market, forecast)` from `ml.prepare_data`.

### Candle features

Choose inputs in **Machine learning → Models and input features** or the Black–Scholes ML forecast. In the entrypoints, use `ML_FEATURE_WINDOW` for the shared lookback and `ML_HORIZON` for the future target. The lookback also controls trailing semivolatility and existing cross-asset correlations. Persistence uses the forecast horizon and HAR-RV keeps its calendar-day windows.

| Input | Meaning |
|---|---|
| `relative_volume` | Volume divided by its previous window mean |
| `parkinson_volatility` | High-low volatility over the window |
| `garman_klass_volatility` | Volatility using the open, high, low and close |
| `close_location_value` | Close within the range from −1 to +1, with 0 for a flat candle |
| `relative_trade_count` | Trade count divided by its previous window mean |
| `average_trade_size` | Quote volume per trade in USDT |
| `relative_average_trade_size` | Average trade size divided by its previous window mean |
| `trade_imbalance` | Buyer-initiated minus seller-initiated base volume divided by total volume |
| `absolute_trade_imbalance` | Magnitude of the current imbalance |
| `rolling_trade_imbalance` | Net initiated volume divided by total volume over the window |
| `vwap_deviation` | Log of close divided by the current candle's volume-weighted average price |
| `amihud_illiquidity` | Window mean of absolute simple return per million USDT traded |

The first four inputs use ordinary OHLCV candles. The remaining eight require the expanded Binance archive. Updating a five-field crypto archive rebuilds it with quote volume, trade count and both taker-buy volumes. Relative inputs exclude the current candle from their reference mean. Other trailing windows include it. Both range volatility estimates are per candle. Undefined ratios are excluded when selected.

The ML pipeline filters rows using the selected features, the target and the inputs needed by active benchmarks. An unused correlation no longer requires downloading the related asset. A selected HAR-RV benchmark still needs its full history even when the ML model omits HAR inputs.

Every task reports a benchmark alongside selected models. Direction uses a majority-direction benchmark. Return reports median-return and zero-return benchmarks. Volatility reports a persistence benchmark. Kou reports a persistence benchmark for each parameter, using the current estimate at each forecast date. Crypto volatility can also report the HAR-RV benchmark using `ML_HAR_WINDOWS_DAYS`; the app exposes those windows as model input features too, selected by default and removable in the feature picker. The benchmark is evaluated separately from the selected models. Stocks leave HAR-RV disabled.

For a standard next-day HAR-RV comparison, use 1-hour bars with a 24-bar prediction horizon. With the default 1-, 7-, and 30-day HAR windows, a 14-day minimum training span, and 7-day validation and final test periods, allow at least 65 days of data.

## Reading market data

```python
from data import MarketData

market = MarketData("data/local/crypto_data.npz")
candles = market.candles("BTCUSDT")
prices = market.close("BTCUSDT")
volume = market.volume("BTCUSDT")
returns = market.returns("BTCUSDT")
```

Candles are a pandas DataFrame. Prices, volume and simple returns are Series with UTC timestamps. A return belongs to the later candle in each pair. The first return therefore starts at the second timestamp.

Use `market.tickers`, `market.information`, `market.interval` and `market.timestamps` to inspect the archive. For a known interval, `market.bars_per_day` counts bars in 24 hours. Stock exchanges have shorter trading sessions. For older archives without a saved interval, `market.infer_interval()` estimates it from timestamp spacing.

The instance loads the price array only on first access and reuses it. Create a new instance after updating an archive.

## Project layout

```text
Quant/
├── analysis/          # Reusable market calculations
├── app/               # Streamlit browser interface
├── data/
│   ├── market_data.py # MarketData archive reader
│   ├── providers/     # Yahoo Finance and Binance data functions
│   ├── archive/       # Settings, merge logic, and fetch commands
│   └── local/         # Downloaded archives and saved settings, excluded from Git
├── ml/
│   ├── datasets/      # Features, targets, and Kou dataset preparation
│   ├── tasks/         # Training routines by prediction target
│   ├── benchmarks/    # Baseline forecasts
│   ├── evaluation/    # Walk-forward and horizon comparisons
│   ├── models.py      # Shared estimator creation and fitting
│   ├── settings.py      # Forecast, validation and model settings
│   ├── prepare_data.py  # Public dataset preparation function
│   └── train_models.py  # Main ML workflow coordinator
├── options/           # Option pricing models
│   ├── black_scholes/ # Black–Scholes pricing and implied volatility
│   ├── heston/        # Heston estimation and pricing
│   └── kou/           # Kou estimation and pricing
├── plots/             # Plot functions and generated plot results
├── cpp/               # C++ functions and Python bridge
├── entrypoints/       # Stocks, crypto, and options launch files
├── Makefile           # Install, build, and run commands
└── requirements.txt   # Python dependencies
```

Downloaded arrays, archive settings, and generated plots are local outputs and are excluded from Git. The archives are updated from the Archive page or with the fetch Make targets.

This is an educational research project. Model scores are experiments on historical data, not evidence that a model will predict future prices reliably.

## C++ library

On macOS, `make cpp` builds the shared library. Rebuild it after changing `cpp/functions.cpp` or `cpp/functions.h`. The interface is declared in `cpp/functions.h`; `cpp/bridge.py` loads the compiled library and passes arrays between Python and C++.
