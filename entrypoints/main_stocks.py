import numpy as np

from data.providers.yahoo import DATA_FILE
from ml.train_models import train_models
from plots import compare_stocks, plot_features, plot_high_low, plot_high_low_range, plot_returns, plot_rolling_correlation, plot_stock, plot_volatility


AVAILABLE_STOCK_TICKERS = (
    "MSFT", "GOOGL", "AMZN", "META", "ORCL", "PLTR", "NVDA", "AMD", "AVGO", "TSM", "ASML", "MU", "ANET", "DELL", "VRT", "ETN", "EQIX", "DLR", "CEG",
)

MODE = "plot"  # Choose "plot" or "ml".

YAHOO_DATA_DAYS = 6
YAHOO_DATA_INTERVAL = "1m"

PLOT_TYPE = "plot_stock"  # Choose plot_stock, compare_stocks, plot_high_low, plot_returns, plot_high_low_range, plot_volatility, plot_features or plot_rolling_correlation.
PLOT_FEATURES = ("rolling_volatility", "parkinson_volatility", "garman_klass_volatility")
PLOT_MODE = "Comparison"  # Individual, Comparison, Against price, Against volatility or Against signed volatility
PLOT_DATES = None  # Optional pair of UTC dates in YYYY-MM-DD format
PLOT_NORMALISE = False
PLOT_TICKER = "NVDA"
PLOT_SECOND_TICKER = "AMD"
PLOT_TICKERS = (PLOT_TICKER, PLOT_SECOND_TICKER) if PLOT_TYPE in ("compare_stocks", "plot_rolling_correlation") else (PLOT_TICKER,)

ML_TARGET_TICKER = "NVDA"
ML_TASK = "return"  # Choose "direction", "return", or "volatility".
ML_MODELS = ("decision_tree",)  # Select one or more: direction has logistic_regression/decision_tree; return and volatility have linear_regression/decision_tree.
ML_TREE_MAX_DEPTH = 3
# Choose from simple_return, rolling_volatility, past_positive_semivolatility, past_negative_semivolatility, past_signed_semivolatility, and selected correlation columns.
ML_FEATURES = ("simple_return", "rolling_volatility", "past_signed_semivolatility", "correlation_amd", "correlation_avgo")
# HAR-RV is currently enabled for crypto's continuous 24/7 timestamps.
ML_HAR_WINDOWS_DAYS = ()
ML_HORIZON = 60
ML_FEATURE_WINDOW = 30
ML_TEST_DAYS = 1
ML_VALIDATION_FOLDS = 1
ML_FINAL_TEST_DAYS = 1
ML_RELATED_TICKERS = tuple(ticker for ticker in AVAILABLE_STOCK_TICKERS if ticker != ML_TARGET_TICKER and f"correlation_{ticker.lower()}" in ML_FEATURES)
ML_TICKERS = (ML_TARGET_TICKER,) + ML_RELATED_TICKERS


def main():
    if not DATA_FILE.exists():
        raise SystemExit("No saved stock data; run `make fetch-stocks` or update it from the app's Archive page first.")
    with np.load(DATA_FILE, allow_pickle=False) as saved:
        saved_tickers = saved["tickers"].astype(str).tolist()
        interval = str(saved["interval"].item()) if "interval" in saved.files else ""
    required_tickers = ML_TICKERS if MODE == "ml" else PLOT_TICKERS
    if not interval or not set(required_tickers).issubset(saved_tickers):
        raise SystemExit("Saved stock data does not contain the configured tickers or interval metadata; update it from the Archive page first.")

    if MODE == "ml":
        train_models(target_ticker=ML_TARGET_TICKER, related_tickers=ML_RELATED_TICKERS, volatility_window=ML_FEATURE_WINDOW, correlation_window=ML_FEATURE_WINDOW, horizon=ML_HORIZON, interval=interval, task=ML_TASK, model_names=ML_MODELS, tree_max_depth=ML_TREE_MAX_DEPTH, har_windows_days=ML_HAR_WINDOWS_DAYS, features=ML_FEATURES, data_file=DATA_FILE, test_days=ML_TEST_DAYS, validation_folds=ML_VALIDATION_FOLDS, final_test_days=ML_FINAL_TEST_DAYS)
        return

    if PLOT_TYPE == "plot_stock":
        saved_plot = plot_stock(PLOT_TICKER, data_file=DATA_FILE)
    elif PLOT_TYPE == "compare_stocks":
        saved_plot = compare_stocks([PLOT_TICKER, PLOT_SECOND_TICKER], data_file=DATA_FILE)
    elif PLOT_TYPE == "plot_high_low":
        saved_plot = plot_high_low(PLOT_TICKER, data_file=DATA_FILE)
    elif PLOT_TYPE == "plot_returns":
        saved_plot = plot_returns(PLOT_TICKER, interval, data_file=DATA_FILE)
    elif PLOT_TYPE == "plot_high_low_range":
        saved_plot = plot_high_low_range(PLOT_TICKER, interval, data_file=DATA_FILE)
    elif PLOT_TYPE == "plot_features":
        saved_plot = plot_features(PLOT_TICKER, PLOT_FEATURES, PLOT_MODE, ML_FEATURE_WINDOW, interval, DATA_FILE, PLOT_DATES, PLOT_NORMALISE, compress_gaps=True)
    elif PLOT_TYPE == "plot_volatility":
        saved_plot = plot_volatility(PLOT_TICKER, ML_FEATURE_WINDOW, interval, data_file=DATA_FILE)
    elif PLOT_TYPE == "plot_rolling_correlation":
        saved_plot = plot_rolling_correlation(PLOT_TICKER, PLOT_SECOND_TICKER, ML_FEATURE_WINDOW, interval, data_file=DATA_FILE)

    print(f"Saved high-resolution plot to {saved_plot}")


if __name__ == "__main__":
    main()
