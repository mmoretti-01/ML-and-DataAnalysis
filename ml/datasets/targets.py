"""Add future prediction targets to a feature dataframe."""

import numpy as np

from analysis import forward_direction


def add_future_target(frame, prices, timestamps, horizon, bar_duration, task):
    label_times = timestamps[horizon:] - timestamps[:-horizon]
    valid_horizon = label_times == bar_duration * horizon

    if task == "volatility":
        log_returns = np.log1p(frame["simple_return"].to_numpy()[1:])
        cumulative_squared_returns = np.r_[0, np.cumsum(log_returns**2)]
        future_volatility = np.sqrt(cumulative_squared_returns[horizon:] - cumulative_squared_returns[:-horizon])
        future_volatility[~valid_horizon] = np.nan
        frame["future_volatility"] = np.r_[future_volatility, np.full(horizon, np.nan)]
    elif task == "return":
        future_returns = prices[horizon:] / prices[:-horizon] - 1
        future_returns[~valid_horizon] = np.nan
        frame["future_return"] = np.r_[future_returns, np.full(horizon, np.nan)]
    else:
        labels = forward_direction(prices, horizon)
        labels[~valid_horizon] = np.nan
        frame["future_direction"] = np.r_[labels, np.full(horizon, np.nan)]

    return frame
