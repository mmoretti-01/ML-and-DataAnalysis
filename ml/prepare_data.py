"""Load saved prices and coordinate ML dataset preparation."""

import numpy as np
import pandas as pd

from analysis.candle_features import add_candle_features
from data.market_data import MarketData
from data.time_utils import interval_to_minutes
from ml.datasets.features import build_past_features
from ml.datasets.kou import prepare_kou_dataset
from ml.datasets.targets import add_future_target
from ml.settings import ForecastSettings


def load_prices(market, target_ticker, related_tickers):
    candles = market.candles(target_ticker)
    valid = np.isfinite(candles["Close"].to_numpy())
    prices = {ticker: market.close(ticker).to_numpy()[valid] for ticker in (target_ticker, *related_tickers)}
    return prices, market.timestamps[valid], candles.loc[valid].reset_index(drop=True)


def feature_history(ticker, features, window, interval, data_file, dates):
    prices, timestamps, candles = load_prices(MarketData(data_file), ticker, ())
    if len(timestamps) <= window:
        raise ValueError("Choose a lookback shorter than the available history.")

    required = set(features)
    frame = build_past_features(prices, timestamps, ticker, (), window, 1, interval_to_minutes(interval), (), required)
    add_candle_features(frame, candles, required, window)

    # Slice after calculating the features so earlier candles warm up the window.
    frame = frame.set_index("timestamp")
    frame = frame[list(features)]
    if dates:
        frame = frame.loc[str(dates[0]):str(dates[1])]
    if frame.empty or (frame.count() < 2).any():
        raise ValueError("Each feature needs at least two values. Extend the date range or shorten the lookback.")
    return frame


def prepare_dataset(market: MarketData, forecast: ForecastSettings, include_latest_kou=False):
    ticker = forecast.ticker
    task = forecast.task
    horizon = forecast.horizon
    required = set(forecast.features)
    related = tuple(name for name in market.tickers if name != ticker and f"correlation_{name.lower()}" in required)
    prices, timestamps, candles = load_prices(market, ticker, related)
    interval_minutes = interval_to_minutes(market.interval)
    bar_duration = pd.Timedelta(minutes=interval_minutes)

    if task == "kou_parameters":
        window = forecast.kou_window_days * market.bars_per_day
        step = forecast.kou_step_days * market.bars_per_day
        return prepare_kou_dataset(prices, timestamps, ticker, interval_minutes, bar_duration, horizon, window, step, include_latest_kou, forecast.kou_sample_bars)

    har_windows_days = forecast.har_windows_days if task == "volatility" else ()
    if task == "volatility":
        required.update(["simple_return", "past_realized_volatility", "ewma_variance"])
        required.update(f"har_rv_{days}d" for days in har_windows_days)

    frame = build_past_features(prices, timestamps, ticker, related, forecast.window, horizon, interval_minutes, har_windows_days, required)
    add_candle_features(frame, candles, required, forecast.window)
    frame = add_future_target(frame, prices[ticker], timestamps, horizon, bar_duration, task)
    required.add(f"future_{task}")
    unknown = required.difference(frame.columns)
    if unknown:
        raise ValueError(f"Unavailable features: {sorted(unknown)}")
    return frame.dropna(subset=sorted(required)).reset_index(drop=True)
