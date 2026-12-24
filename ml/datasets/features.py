"""Build features using information available at each timestamp."""

import numpy as np
import pandas as pd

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


def build_past_features(prices, timestamps, target_ticker, related_tickers, volatility_window, correlation_window, horizon, interval_minutes, har_windows_days):
    target_returns = simple_returns(prices[target_ticker])
    log_returns = np.r_[0.0, np.log1p(target_returns)]
    bars_per_day = 1440 // interval_minutes
    ewma_decay = 0.94 ** (1 / bars_per_day)
    ewma_variance = np.zeros(len(timestamps))
    for position in range(1, len(timestamps)):
        ewma_variance[position] = ewma_decay * ewma_variance[position - 1] + (1 - ewma_decay) * log_returns[position] ** 2

    frame = pd.DataFrame({"timestamp": timestamps})
    frame["spot_price"] = prices[target_ticker]
    frame["simple_return"] = np.r_[np.nan, target_returns]
    frame["ewma_variance"] = ewma_variance
    frame["rolling_volatility"] = np.r_[np.full(volatility_window, np.nan), rolling_volatility(target_returns, volatility_window)]

    for ticker in related_tickers:
        related_returns = simple_returns(prices[ticker])
        frame[f"correlation_{ticker.lower()}"] = np.r_[np.full(correlation_window, np.nan), rolling_correlation(target_returns, related_returns, correlation_window)]

    frame["past_realized_volatility"] = past_realized_volatility(np.log1p(target_returns), horizon)
    past_positive = rolling_semivolatility(target_returns, horizon, "positive")
    past_negative = rolling_semivolatility(target_returns, horizon, "negative")
    frame["past_positive_semivolatility"] = np.r_[np.full(horizon, np.nan), past_positive]
    frame["past_negative_semivolatility"] = np.r_[np.full(horizon, np.nan), past_negative]
    past_signed = np.where(past_positive >= past_negative, past_positive, -past_negative)
    frame["past_signed_semivolatility"] = np.r_[np.full(horizon, np.nan), past_signed]

    for days in har_windows_days:
        frame[f"har_rv_{days}d"] = past_har_variance(log_returns, days, bars_per_day)

    return frame
