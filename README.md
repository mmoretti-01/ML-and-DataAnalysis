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
├── main.py            # Main settings and entry point
└── requirements.txt   # Python packages
```

Downloaded market data and generated plots are local outputs. They are excluded from Git; running the project fetches the data again.

## Setup

From the project folder, install the packages into your active Python environment:

```bash
python -m pip install -r requirements.txt
```

## Run

Edit the settings near the top of `main.py`, then run:

```bash
python main.py
```

Set `PLOT_NUMBER = 0` to fetch the selected Binance crypto pairs and run the ML routine. The target, related tickers, task, interval, data history and prediction horizon are controlled in `main.py`.

Set `PLOT_NUMBER` from `1` to `7` to fetch Yahoo Finance data and make one of the plots listed in `PLOT_TYPES`.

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
