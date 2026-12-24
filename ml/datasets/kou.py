"""Prepare rolling Kou parameter estimates and their future targets."""

import numpy as np
import pandas as pd

from data.time_utils import days_to_bars
from options.kou.estimation import boundary_counts, estimate_rolling_kou_parameters


def prepare_kou_dataset(prices, timestamps, target_ticker, interval_minutes, bar_duration, horizon, kou_estimation_window, kou_estimate_step, include_latest_kou, kou_sample_bars):
    target_prices = prices[target_ticker]
    target_returns = np.diff(target_prices) / target_prices[:-1]
    if kou_estimate_step < 1 or horizon < 1 or horizon % kou_estimate_step:
        raise ValueError("The Kou horizon must be a positive multiple of the estimation step.")
    if kou_sample_bars < 1 or kou_estimation_window % kou_sample_bars or kou_estimate_step % kou_sample_bars:
        raise ValueError("Choose a sampling interval that divides both the Kou window and step.")
    if kou_estimation_window < 2 * kou_sample_bars or len(target_returns) < kou_estimation_window + horizon:
        raise ValueError("Check the Kou window and horizon. Each window needs at least two returns and enough history for a complete forecast.")
    if not (timestamps[1:] - timestamps[:-1] == bar_duration).all():
        raise ValueError("Kou needs evenly spaced prices. Check the archive for missing bars.")

    spot = pd.Series(target_prices, index=timestamps, name="spot_price")
    start = (len(target_returns) - kou_estimation_window) % kou_estimate_step
    sampled = spot.iloc[start::kou_sample_bars]
    returns = np.log(sampled).diff().iloc[1:]
    periods_per_year = days_to_bars(365, interval_minutes) / kou_sample_bars
    estimates = estimate_rolling_kou_parameters(returns, periods_per_year, kou_estimation_window // kou_sample_bars, kou_estimate_step // kou_sample_bars)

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
