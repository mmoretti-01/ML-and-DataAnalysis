"""Prepare and preview a small ML dataset from the saved stock data."""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis import forward_direction, rolling_correlation, rolling_semivolatility, rolling_volatility, simple_returns
from options.kou.estimation import estimate_rolling_kou_parameters


DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "stock_data.npz"
TARGET_TICKER = "AMD"
RELATED_TICKERS = ("AVGO", "TSM", "ASML")
VOLATILITY_WINDOW = 30
CORRELATION_WINDOW = 30
HORIZON = 15
INTERVAL = "1m"


def past_realized_volatility(returns, window_bars, days=1):
    """Calculate trailing realized volatility on a daily scale."""
    cumulative_squared_returns = np.r_[0, np.cumsum(returns**2)]
    values = np.sqrt((cumulative_squared_returns[window_bars:] - cumulative_squared_returns[:-window_bars]) / days)
    return np.r_[np.full(window_bars, np.nan), values]


def past_har_volatility(returns, timestamps, days, interval_minutes):
    bars_per_day = int(1440 / interval_minutes)
    window_bars = days * bars_per_day
    values = np.full(len(timestamps), np.nan)
    daily_times = np.flatnonzero((timestamps.hour == 0) & (timestamps.minute == 0))
    for position in daily_times:
        window = returns[position - window_bars : position]
        if len(window) == window_bars:
            daily_volatility = np.sqrt(np.sum(window.reshape(days, bars_per_day) ** 2, axis=1))
            values[position] = np.mean(daily_volatility)
    return values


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
):
    with np.load(data_file, allow_pickle=False) as saved:
        data = saved["data"]
        tickers = saved["tickers"].astype(str).tolist()
        information = saved["information"].astype(str).tolist()
        timestamps = pd.to_datetime(saved["timestamps"], utc=True)

    minutes_per_unit = {"m": 1, "h": 60, "d": 1440}
    interval_minutes = int(interval[:-1]) * minutes_per_unit[interval[-1]]
    bar_duration = pd.Timedelta(minutes=interval_minutes)
    close_column = information.index("Close")
    prices = {
        ticker: data[tickers.index(ticker), close_column]
        for ticker in (target_ticker,) + tuple(related_tickers)
    }
    target_has_price = np.isfinite(prices[target_ticker])
    timestamps = timestamps[target_has_price]
    prices = {ticker: values[target_has_price] for ticker, values in prices.items()}

    target_returns = simple_returns(prices[target_ticker])
    if task == "kou_parameters":
        log_returns = pd.Series(np.log1p(target_returns), index=timestamps[1:])
        parameter_estimates = estimate_rolling_kou_parameters(log_returns, 365 * 1440 / interval_minutes, kou_estimation_window, kou_estimate_step)
        current_parameters = parameter_estimates.add_prefix("kou_")
        future_parameters = parameter_estimates.shift(-(horizon // kou_estimate_step)).add_prefix("future_")
        future_parameters["target_timestamp"] = pd.Series(parameter_estimates.index, index=parameter_estimates.index).shift(-(horizon // kou_estimate_step))
        spot_prices = pd.Series(prices[target_ticker], index=timestamps, name="spot_price")
        dataset = spot_prices.to_frame().join(current_parameters).join(future_parameters).reset_index().rename(columns={"index": "timestamp"})
        dataset = dataset[dataset["target_timestamp"] - dataset["timestamp"] == bar_duration * horizon]
        return dataset.drop(columns="target_timestamp").dropna().reset_index(drop=True)

    frame = pd.DataFrame({"timestamp": timestamps})
    frame["spot_price"] = prices[target_ticker]
    frame["simple_return"] = np.r_[np.nan, target_returns]
    frame["rolling_volatility"] = np.r_[
        np.full(volatility_window, np.nan),
        rolling_volatility(target_returns, volatility_window),
    ]

    for ticker in related_tickers:
        related_returns = simple_returns(prices[ticker])
        frame[f"correlation_{ticker.lower()}"] = np.r_[
            np.full(correlation_window, np.nan),
            rolling_correlation(target_returns, related_returns, correlation_window),
        ]

    label_times = timestamps[horizon:] - timestamps[:-horizon]
    valid_horizon = label_times == bar_duration * horizon

    frame["past_realized_volatility"] = past_realized_volatility(target_returns, horizon)
    past_positive_semivolatility = rolling_semivolatility(target_returns, horizon, "positive")
    past_negative_semivolatility = rolling_semivolatility(target_returns, horizon, "negative")
    frame["past_positive_semivolatility"] = np.r_[np.full(horizon, np.nan), past_positive_semivolatility]
    frame["past_negative_semivolatility"] = np.r_[np.full(horizon, np.nan), past_negative_semivolatility]
    past_signed_semivolatility = np.where(
        past_positive_semivolatility >= past_negative_semivolatility,
        past_positive_semivolatility,
        -past_negative_semivolatility,
    )
    frame["past_signed_semivolatility"] = np.r_[
        np.full(horizon, np.nan), past_signed_semivolatility
    ]

    for days in har_windows_days:
        frame[f"har_rv_{days}d"] = past_har_volatility(target_returns, timestamps, days, interval_minutes)

    if task == "volatility":
        cumulative_squared_returns = np.r_[0, np.cumsum(target_returns**2)]
        future_volatility = np.sqrt(cumulative_squared_returns[horizon:] - cumulative_squared_returns[:-horizon])
        future_volatility[~valid_horizon] = np.nan
        frame["future_volatility"] = np.r_[
            future_volatility, np.full(horizon, np.nan)
        ]
    elif task == "return":
        future_returns = prices[target_ticker][horizon:] / prices[target_ticker][:-horizon] - 1
        future_returns[~valid_horizon] = np.nan
        frame["future_return"] = np.r_[future_returns, np.full(horizon, np.nan)]
    else:
        labels = forward_direction(prices[target_ticker], horizon)
        labels[~valid_horizon] = np.nan
        frame["future_direction"] = np.r_[labels, np.full(horizon, np.nan)]

    dataset = frame.dropna().reset_index(drop=True)
    if har_windows_days:
        dataset = dataset[(dataset["timestamp"].dt.hour == 0) & (dataset["timestamp"].dt.minute == 0)]
    return dataset.reset_index(drop=True)


if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"Usable rows: {len(dataset)}")
    print(dataset.head(10).to_string(index=False))
