"""Load saved prices and coordinate ML dataset preparation."""

from pathlib import Path

import numpy as np
import pandas as pd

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
    return prices, timestamps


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
):
    prices, timestamps = load_prices(data_file, target_ticker, related_tickers)
    interval_minutes = int(interval[:-1]) * {"m": 1, "h": 60, "d": 1440}[interval[-1]]
    bar_duration = pd.Timedelta(minutes=interval_minutes)

    if task == "kou_parameters":
        return prepare_kou_dataset(prices, timestamps, target_ticker, interval_minutes, bar_duration, horizon, kou_estimation_window, kou_estimate_step, include_latest_kou, kou_sample_bars)

    frame = build_past_features(prices, timestamps, target_ticker, related_tickers, volatility_window, correlation_window, horizon, interval_minutes, har_windows_days)
    frame = add_future_target(frame, prices[target_ticker], timestamps, horizon, bar_duration, task)
    return frame.dropna().reset_index(drop=True)


if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"Usable rows: {len(dataset)}")
    print(dataset.head(10).to_string(index=False))
