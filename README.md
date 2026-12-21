# ML & DataAnalysis

A small Python project for exploring market data, plotting returns, volatility and correlations, and building simple forecasting models.

## Project layout

```text
Quant/
├── analysis/          # Returns, volatility, correlation and range calculations
├── data/              # Yahoo Finance and Binance data fetching
├── ml/                # ML dataset preparation and model training
├── plots/             # Plot functions and generated plot results
├── cpp/               # C++ experiments
├── main_crypto.py     # Crypto data and ML settings
├── main_stocks.py     # Yahoo data and plot settings
└── requirements.txt   # Python packages
```

Downloaded market data and generated plots are local outputs. They are excluded from Git; running the project fetches the data again.

## Setup

From the project folder, install the packages into your active Python environment:

```bash
python -m pip install -r requirements.txt
```

Before running either entrypoint, compile the C++ library once using the command in the C++ section below. Recompile it after changing a C++ source file.

## Run

Choose an entrypoint and edit its settings near the top.

Each entrypoint has a `MODE` setting: use `"plot"` for a plot or `"ml"` for the ML routine.

Run the crypto entrypoint:

```bash
python main_crypto.py
```

In `main_crypto.py`, choose the crypto tickers and data interval. For ML, `ML_TASK` chooses the target (`future_direction` or `future_volatility`) and `ML_FEATURES` lists the columns used as inputs. Past signed semivolatility has the magnitude of the larger past upside or downside semivolatility; its sign indicates which side was larger. Correlation features determine which related crypto pairs are fetched. For plots, set `PLOT_TYPE` and the ticker or ticker pair.

Run the stocks entrypoint:

```bash
python main_stocks.py
```

In `main_stocks.py`, set `MODE` to plot or ML. For plots, write the plot function name in `PLOT_TYPE` and choose ticker names directly. For ML, set the target, `ML_TASK`, and `ML_FEATURES`. Each mode fetches the data it needs into the stocks or crypto archive.

Plots keep all saved observations. Stock plots space observed bars equally, compressing overnight and weekend gaps; crypto plots use actual elapsed time, so any missing hours remain visible as gaps.

## Main folders

- `analysis/` contains reusable calculations such as returns, rolling volatility and correlations.
- `data/` contains the data fetchers and array export code. The `.npz` files they create are not stored in Git.
- `ml/prepare_data.py` builds timestamp-aligned features and targets from the saved market data.
- `ml/train_models.py` trains the current simple models and prints their scores.
- `plots/functions/` contains individual plots. Generated images go to `plots/results/`.

This is an educational research project. Model scores are experiments on historical data, not evidence that a model will predict future prices reliably.

## C++ functions

The C++ interface is in `cpp/functions.h`. On macOS, compile the library from the project folder:

```bash
clang++ -std=c++17 -dynamiclib cpp/functions.cpp -o cpp/libfunctions.dylib
```

The header declares rolling volatility, semivolatility and correlation functions, and `cpp/functions.cpp` implements them. `cpp/bridge.py` loads the compiled library and passes arrays between Python and C++. Recompile the library after changing the C++ source.
