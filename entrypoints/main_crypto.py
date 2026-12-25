import numpy as np

from data.time_utils import days_to_bars, interval_to_minutes
from data.providers.binance import DATA_FILE


AVAILABLE_CRYPTO_TICKERS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "TRXUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT", "LTCUSDT", "BCHUSDT", "DOTUSDT")

MODE = "ml"  # Choose "ml" or "plot".

PLOT_TYPE = "plot_stock"  # Choose plot_stock, compare_stocks, plot_high_low, plot_returns, plot_high_low_range, plot_volatility, plot_features or plot_rolling_correlation.
PLOT_FEATURES = ("rolling_volatility", "parkinson_volatility", "garman_klass_volatility")
PLOT_MODE = "Comparison"  # Individual, Comparison, Against price, Against volatility or Against signed volatility
PLOT_DATES = None  # Optional pair of UTC dates in YYYY-MM-DD format
PLOT_NORMALISE = False
PLOT_TICKER = "BTCUSDT"
PLOT_SECOND_TICKER = "ETHUSDT"

ML_TARGET_TICKER = "BTCUSDT"
ML_TASK = "return"  # Choose direction, return, volatility, or kou_parameters.
ML_MODELS = ("decision_tree",)  # Direction: logistic_regression/decision_tree; other tasks: linear_regression/decision_tree.
ML_TREE_MAX_DEPTH = 3
ML_HAR_WINDOWS_DAYS = (1, 7, 30)  # Automatically benchmarked when ML_TASK is "volatility".
ML_KOU_ESTIMATION_WINDOW_DAYS = 30
ML_KOU_ESTIMATE_STEP_DAYS = 1
ML_KOU_HORIZON_DAYS = 1
ML_KOU_SAMPLE_BARS = 1  # Use 5 for five-minute returns on a one-minute archive.
# For a standard next-day HAR-RV comparison, use 1h bars and ML_HORIZON=24.
# Additional candle inputs are listed in analysis/candle_features.py.
ML_FEATURES = ("simple_return", "rolling_volatility")
ML_HORIZON = 60
ML_FEATURE_WINDOW = 30
ML_TEST_DAYS = 7
ML_VALIDATION_FOLDS = 2
ML_FINAL_TEST_DAYS = 7

CRYPTO_DATA_DAYS = 365
CRYPTO_DATA_INTERVAL = "1m"

ML_RELATED_TICKERS = () if ML_TASK == "kou_parameters" else tuple(ticker for ticker in AVAILABLE_CRYPTO_TICKERS if ticker != ML_TARGET_TICKER and f"correlation_{ticker.lower()}" in ML_FEATURES)
ML_TICKERS = (ML_TARGET_TICKER,) + ML_RELATED_TICKERS
PLOT_TICKERS = (PLOT_TICKER, PLOT_SECOND_TICKER) if PLOT_TYPE in ("compare_stocks", "plot_rolling_correlation") else (PLOT_TICKER,)
CRYPTO_DATA_TICKERS = tuple(dict.fromkeys((*ML_TICKERS, *PLOT_TICKERS)))


def main():
    if not DATA_FILE.exists():
        raise SystemExit("No saved crypto data; run `make fetch-crypto` first.")
    with np.load(DATA_FILE, allow_pickle=False) as saved:
        saved_tickers = saved["tickers"].astype(str).tolist()
        saved_interval = str(saved["interval"].item()) if "interval" in saved.files else ""
    required_tickers = ML_TICKERS if MODE == "ml" else PLOT_TICKERS
    if not saved_interval or not set(required_tickers).issubset(saved_tickers):
        raise SystemExit("Saved crypto data does not contain the configured tickers or interval metadata; update it from the Archive page first.")

    if MODE == "ml":
        from ml.train_models import train_models

        interval_minutes = interval_to_minutes(saved_interval)
        bars_per_day = days_to_bars(1, interval_minutes)
        horizon = ML_KOU_HORIZON_DAYS * bars_per_day if ML_TASK == "kou_parameters" else ML_HORIZON
        train_models(target_ticker=ML_TARGET_TICKER, related_tickers=ML_RELATED_TICKERS, volatility_window=ML_FEATURE_WINDOW, correlation_window=ML_FEATURE_WINDOW, horizon=horizon, interval=saved_interval, task=ML_TASK, model_names=ML_MODELS, tree_max_depth=ML_TREE_MAX_DEPTH, har_windows_days=ML_HAR_WINDOWS_DAYS, features=ML_FEATURES, data_file=DATA_FILE, test_days=ML_TEST_DAYS, validation_folds=ML_VALIDATION_FOLDS, final_test_days=ML_FINAL_TEST_DAYS, kou_estimation_window=ML_KOU_ESTIMATION_WINDOW_DAYS * bars_per_day, kou_estimate_step=ML_KOU_ESTIMATE_STEP_DAYS * bars_per_day, kou_sample_bars=ML_KOU_SAMPLE_BARS)
        return

    from plots import compare_stocks, plot_features, plot_high_low, plot_high_low_range, plot_returns, plot_rolling_correlation, plot_stock, plot_volatility

    if PLOT_TYPE == "plot_stock":
        saved_plot = plot_stock(PLOT_TICKER, data_file=DATA_FILE, compress_gaps=False)
    elif PLOT_TYPE == "compare_stocks":
        saved_plot = compare_stocks([PLOT_TICKER, PLOT_SECOND_TICKER], data_file=DATA_FILE, compress_gaps=False)
    elif PLOT_TYPE == "plot_high_low":
        saved_plot = plot_high_low(PLOT_TICKER, data_file=DATA_FILE, compress_gaps=False)
    elif PLOT_TYPE == "plot_returns":
        saved_plot = plot_returns(PLOT_TICKER, saved_interval, data_file=DATA_FILE, compress_gaps=False)
    elif PLOT_TYPE == "plot_high_low_range":
        saved_plot = plot_high_low_range(PLOT_TICKER, saved_interval, data_file=DATA_FILE, compress_gaps=False)
    elif PLOT_TYPE == "plot_features":
        saved_plot = plot_features(PLOT_TICKER, PLOT_FEATURES, PLOT_MODE, ML_FEATURE_WINDOW, saved_interval, DATA_FILE, PLOT_DATES, PLOT_NORMALISE, compress_gaps=False)
    elif PLOT_TYPE == "plot_volatility":
        saved_plot = plot_volatility(PLOT_TICKER, ML_FEATURE_WINDOW, saved_interval, data_file=DATA_FILE, compress_gaps=False)
    elif PLOT_TYPE == "plot_rolling_correlation":
        saved_plot = plot_rolling_correlation(PLOT_TICKER, PLOT_SECOND_TICKER, ML_FEATURE_WINDOW, saved_interval, data_file=DATA_FILE, compress_gaps=False)

    print(f"Saved high-resolution plot to {saved_plot}")


if __name__ == "__main__":
    main()
