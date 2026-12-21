"""Prepare and preview a small ML dataset from the saved stock data."""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis import forward_direction, rolling_correlation, rolling_semivolatility, rolling_volatility, simple_returns


DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "stock_data.npz"
TARGET_TICKER = "AMD"
RELATED_TICKERS = ("AVGO", "TSM", "ASML")
VOLATILITY_WINDOW = 30
CORRELATION_WINDOW = 30
HORIZON = 15
INTERVAL = "1m"


def prepare_dataset(
    target_ticker=TARGET_TICKER,
    related_tickers=RELATED_TICKERS,
    volatility_window=VOLATILITY_WINDOW,
    correlation_window=CORRELATION_WINDOW,
    horizon=HORIZON,
    interval=INTERVAL,
    task="direction",
    data_file=DATA_FILE,
):
    with np.load(data_file, allow_pickle=False) as saved:
        data = saved["data"]
        tickers = saved["tickers"].astype(str).tolist()
        information = saved["information"].astype(str).tolist()
        timestamps = pd.to_datetime(saved["timestamps"], utc=True)

    minutes_per_unit = {"m": 1, "h": 60, "d": 1440}
    bar_duration = pd.Timedelta(
        minutes=int(interval[:-1]) * minutes_per_unit[interval[-1]]
    )
    close_column = information.index("Close")
    prices = {
        ticker: data[tickers.index(ticker), close_column]
        for ticker in (target_ticker,) + tuple(related_tickers)
    }
    target_has_price = np.isfinite(prices[target_ticker])
    timestamps = timestamps[target_has_price]
    prices = {ticker: values[target_has_price] for ticker, values in prices.items()}

    target_returns = simple_returns(prices[target_ticker])
    frame = pd.DataFrame({"timestamp": timestamps})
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

    past_windows = (
        target_returns[start : start + horizon]
        for start in range(len(target_returns) - horizon + 1)
    )
    past_volatility = np.array(
        [np.sqrt(np.sum(window**2)) for window in past_windows]
    )
    frame["past_realized_volatility"] = np.r_[
        np.full(horizon, np.nan), past_volatility
    ]
    past_positive_semivolatility = rolling_semivolatility(target_returns, horizon, "positive")
    past_negative_semivolatility = rolling_semivolatility(target_returns, horizon, "negative")
    past_signed_semivolatility = np.where(
        past_positive_semivolatility >= past_negative_semivolatility,
        past_positive_semivolatility,
        -past_negative_semivolatility,
    )
    frame["past_signed_semivolatility"] = np.r_[
        np.full(horizon, np.nan), past_signed_semivolatility
    ]

    if task == "volatility":
        future_windows = (
            target_returns[start : start + horizon]
            for start in range(len(target_returns) - horizon + 1)
        )
        future_volatility = np.array(
            [np.sqrt(np.sum(window**2)) for window in future_windows]
        )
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

    return frame.dropna().reset_index(drop=True)


if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"Usable rows: {len(dataset)}")
    print(dataset.head(10).to_string(index=False))
