"""Build features using information available at each timestamp."""

import numpy as np
import pandas as pd

from data.time_utils import days_to_bars
from analysis import rolling_correlation, rolling_semivolatility, rolling_volatility, simple_returns


def past_realized_volatility(returns, window_bars, days=1):
    """Calculate trailing realized volatility on a daily scale."""
    cumulative_squared_returns = np.r_[0, np.cumsum(returns**2)]
    values = np.sqrt((cumulative_squared_returns[window_bars:] - cumulative_squared_returns[:-window_bars]) / days)
    return np.r_[np.full(window_bars, np.nan), values]


def past_har_variance(returns, days, bars_per_day):
    cumulative_squared_returns = np.r_[0, np.cumsum(returns**2)]
    daily_variance = np.full(len(returns), np.nan)
    daily_variance[bars_per_day:] = cumulative_squared_returns[bars_per_day + 1:] - cumulative_squared_returns[1:-bars_per_day]
    values = np.zeros(len(returns))
    for offset in range(days):
        shift = offset * bars_per_day
        values[shift:] += np.nan_to_num(daily_variance[:len(values) - shift])
    values[:days * bars_per_day] = np.nan
    return values / days


def build_past_features(prices, timestamps, target_ticker, related_tickers, volatility_window, correlation_window, horizon, interval_minutes, har_windows_days, required=None):
    target_returns = simple_returns(prices[target_ticker])
    log_returns = np.r_[0.0, np.log1p(target_returns)]
    bars_per_day = days_to_bars(1, interval_minutes)
    frame = pd.DataFrame({"timestamp": timestamps})
    frame["spot_price"] = prices[target_ticker]
    frame["simple_return"] = np.r_[np.nan, target_returns]

    if required is None or "ewma_variance" in required:
        decay = 0.94 ** (1 / bars_per_day)
        variance = np.zeros(len(timestamps))
        for i in range(1, len(timestamps)):
            variance[i] = decay * variance[i - 1] + (1 - decay) * log_returns[i] ** 2
        frame["ewma_variance"] = variance

    if required is None or "rolling_volatility" in required:
        frame["rolling_volatility"] = np.r_[np.full(volatility_window, np.nan), rolling_volatility(target_returns, volatility_window)]

    for ticker in related_tickers:
        related_returns = simple_returns(prices[ticker])
        frame[f"correlation_{ticker.lower()}"] = np.r_[np.full(correlation_window, np.nan), rolling_correlation(target_returns, related_returns, correlation_window)]

    if required is None or "past_realized_volatility" in required:
        frame["past_realized_volatility"] = past_realized_volatility(log_returns[1:], horizon)

    signed = required is None or "past_signed_semivolatility" in required
    if signed or "past_positive_semivolatility" in required:
        positive = rolling_semivolatility(target_returns, volatility_window, "positive")
        frame["past_positive_semivolatility"] = np.r_[np.full(volatility_window, np.nan), positive]
    if signed or "past_negative_semivolatility" in required:
        negative = rolling_semivolatility(target_returns, volatility_window, "negative")
        frame["past_negative_semivolatility"] = np.r_[np.full(volatility_window, np.nan), negative]
    if signed:
        frame["past_signed_semivolatility"] = np.r_[np.full(volatility_window, np.nan), np.where(positive >= negative, positive, -negative)]

    for days in har_windows_days:
        if required is None or f"har_rv_{days}d" in required:
            frame[f"har_rv_{days}d"] = past_har_variance(log_returns, days, bars_per_day)

    return frame
