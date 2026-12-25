"""Load saved prices and coordinate ML dataset preparation."""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.candle_features import add_candle_features
from data.time_utils import interval_to_minutes
from ml.datasets.features import build_past_features
from ml.datasets.kou import prepare_kou_dataset
from ml.datasets.targets import add_future_target


DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "local" / "stock_data.npz"
TARGET_TICKER = "AMD"
RELATED_TICKERS = ("AVGO", "TSM", "ASML")
VOLATILITY_WINDOW = 30
CORRELATION_WINDOW = 30
HORIZON = 15
INTERVAL = "1m"


def load_prices(data_file, target_ticker, related_tickers):
    with np.load(data_file, allow_pickle=False) as saved:
        data = saved["data"]
        tickers = saved["tickers"].astype(str).tolist()
        information = saved["information"].astype(str).tolist()
        timestamps = pd.to_datetime(saved["timestamps"], utc=True)

    close_column = information.index("Close")
    prices = {
        ticker: data[tickers.index(ticker), close_column]
        for ticker in (target_ticker,) + tuple(related_tickers)
    }
    target_has_price = np.isfinite(prices[target_ticker])
    timestamps = timestamps[target_has_price]
    prices = {ticker: values[target_has_price] for ticker, values in prices.items()}
    candles = pd.DataFrame(data[tickers.index(target_ticker)].T, columns=information)
    return prices, timestamps, candles.loc[target_has_price].reset_index(drop=True)


def feature_history(ticker, features, window, interval, data_file, dates):
    prices, timestamps, candles = load_prices(data_file, ticker, ())
    if len(timestamps) <= window:
        raise ValueError("Choose a lookback shorter than the available history.")

    required = set(features)
    frame = build_past_features(prices, timestamps, ticker, (), window, window, 1, interval_to_minutes(interval), (), required)
    add_candle_features(frame, candles, required, window)

    # Slice after calculating the features so earlier candles warm up the window.
    frame = frame.set_index("timestamp")
    frame = frame[list(features)]
    if dates:
        frame = frame.loc[str(dates[0]):str(dates[1])]
    if frame.empty or (frame.count() < 2).any():
        raise ValueError("Each feature needs at least two values. Extend the date range or shorten the lookback.")
    return frame


def prepare_dataset(
    target_ticker=TARGET_TICKER,
    related_tickers=RELATED_TICKERS,
    volatility_window=VOLATILITY_WINDOW,
    correlation_window=CORRELATION_WINDOW,
    horizon=HORIZON,
    interval=INTERVAL,
    task="direction",
    data_file=DATA_FILE,
    har_windows_days=(),
    kou_estimation_window=0,
    kou_estimate_step=1,
    include_latest_kou=False,
    kou_sample_bars=1,
    features=None,
):
    if task == "kou_parameters":
        related_tickers = ()
    elif features is not None:
        related_tickers = tuple(ticker for ticker in related_tickers if f"correlation_{ticker.lower()}" in features)

    prices, timestamps, candles = load_prices(data_file, target_ticker, related_tickers)
    interval_minutes = interval_to_minutes(interval)
    bar_duration = pd.Timedelta(minutes=interval_minutes)

    if task == "kou_parameters":
        return prepare_kou_dataset(prices, timestamps, target_ticker, interval_minutes, bar_duration, horizon, kou_estimation_window, kou_estimate_step, include_latest_kou, kou_sample_bars)

    required = None if features is None else set(features)
    if task == "volatility" and required is not None:
        required.update(["simple_return", "past_realized_volatility", "ewma_variance"])
        required.update(f"har_rv_{days}d" for days in har_windows_days)

    frame = build_past_features(prices, timestamps, target_ticker, related_tickers, volatility_window, correlation_window, horizon, interval_minutes, har_windows_days, required)
    if required:
        add_candle_features(frame, candles, required, volatility_window)
    frame = add_future_target(frame, prices[target_ticker], timestamps, horizon, bar_duration, task)
    if required is None:
        return frame.dropna().reset_index(drop=True)

    required.add(f"future_{task}")
    unknown = required.difference(frame.columns)
    if unknown:
        raise ValueError(f"Unavailable features: {sorted(unknown)}")
    return frame.dropna(subset=sorted(required)).reset_index(drop=True)


if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"Usable rows: {len(dataset)}")
    print(dataset.head(10).to_string(index=False))
