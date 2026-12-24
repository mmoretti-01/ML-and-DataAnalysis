"""Prepare and preview a small ML dataset from the saved stock data."""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis import forward_direction, rolling_correlation, rolling_semivolatility, rolling_volatility, simple_returns
from options.kou.estimation import estimate_rolling_kou_parameters, boundary_counts


DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "local" / "stock_data.npz"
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
        if kou_estimate_step < 1 or horizon < 1 or horizon % kou_estimate_step:
            raise ValueError("The Kou horizon must be a positive multiple of the estimation step.")
        if kou_sample_bars < 1 or kou_estimation_window % kou_sample_bars or kou_estimate_step % kou_sample_bars:
            raise ValueError("Choose a sampling interval that divides both the Kou window and step.")
        if kou_estimation_window < 2 * kou_sample_bars or len(target_returns) < kou_estimation_window + horizon:
            raise ValueError("Check the Kou window and horizon. Each window needs at least two returns and enough history for a complete forecast.")
        if not (timestamps[1:] - timestamps[:-1] == bar_duration).all():
            raise ValueError("Kou needs evenly spaced prices. Check the archive for missing bars.")

        # Anchor the rolling windows at the latest close, even if the archive starts mid-day.
        spot = pd.Series(prices[target_ticker], index=timestamps, name="spot_price")
        start = (len(target_returns) - kou_estimation_window) % kou_estimate_step
        sampled = spot.iloc[start::kou_sample_bars]
        returns = np.log(sampled).diff().iloc[1:]
        periods_per_year = 365 * 1440 / (interval_minutes * kou_sample_bars)
        estimates = estimate_rolling_kou_parameters(returns, periods_per_year, kou_estimation_window // kou_sample_bars, kou_estimate_step // kou_sample_bars)

        # Use the same trailing window for the current estimate and the estimate at expiry.
        current = estimates.drop(columns="annual_drift").add_prefix("kou_")
        future = estimates.drop(columns="annual_drift").shift(-(horizon // kou_estimate_step)).add_prefix("future_")
        inputs = pd.concat([spot.loc[estimates.index], current], axis=1)
        dataset = inputs.join(future).dropna()
        if include_latest_kou:
            dataset = pd.concat([dataset, inputs.tail(1)])
        dataset = dataset.rename_axis("timestamp").reset_index()
        dataset.attrs["boundary_counts"] = boundary_counts(estimates)
        dataset.attrs["window_count"] = len(estimates)
        return dataset

    frame = pd.DataFrame({"timestamp": timestamps})
    frame["spot_price"] = prices[target_ticker]
    frame["simple_return"] = np.r_[np.nan, target_returns]
    log_returns = np.r_[0.0, np.log1p(target_returns)]
    bars_per_day = 1440 // interval_minutes
    ewma_decay = 0.94 ** (1 / bars_per_day)
    ewma_variance = np.zeros(len(timestamps))
    for position in range(1, len(timestamps)):
        ewma_variance[position] = ewma_decay * ewma_variance[position - 1] + (1 - ewma_decay) * log_returns[position] ** 2
    frame["ewma_variance"] = ewma_variance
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

    frame["past_realized_volatility"] = past_realized_volatility(np.log1p(target_returns), horizon)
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
        frame[f"har_rv_{days}d"] = past_har_variance(log_returns, days, bars_per_day)

    if task == "volatility":
        cumulative_squared_returns = np.r_[0, np.cumsum(np.log1p(target_returns) ** 2)]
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
    return dataset.reset_index(drop=True)


if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"Usable rows: {len(dataset)}")
    print(dataset.head(10).to_string(index=False))
