"""Daily historical forecasts of variance accumulated over the option lifetime."""

import numpy as np
import pandas as pd

from data.time_utils import days_to_bars
from options.heston.parameters import HestonParameters
from options.heston.estimation import estimate_rolling_heston_parameters


def expected_variance(initial_variance, kappa, theta, years):
    """Conditional mean of the variance rate at expiry."""
    return theta + (initial_variance - theta) * np.exp(-kappa * years)


def expected_integrated_variance(initial_variance, kappa, theta, years):
    """Conditional mean of variance accumulated from today through expiry."""
    return theta * years + (initial_variance - theta) * (-np.expm1(-kappa * years)) / kappa


def backtest_heston(prices, interval_minutes, window_days, horizon_days, block_hours=1, mode="rolling", parameter_targets=False, max_lag_hours=72):
    if horizon_days < 1 or interval_minutes <= 0 or 1440 % interval_minutes:
        raise ValueError("Choose a positive horizon and a candle interval that divides a day.")
    if not np.isfinite(prices).all() or (prices <= 0).any() or not (prices.index.to_series().diff().iloc[1:] == pd.Timedelta(minutes=interval_minutes)).all():
        raise ValueError("Heston needs positive, evenly spaced closing prices without gaps.")
    bars_per_day = days_to_bars(1, interval_minutes)
    horizon = horizon_days * bars_per_day
    if len(prices) <= window_days * bars_per_day + horizon:
        raise ValueError("The archive must cover the estimation window and forecast horizon.")
    log_returns = np.log(prices).diff().iloc[1:]
    estimates = estimate_rolling_heston_parameters(log_returns, bars_per_day, window_days, block_hours, mode, max_lag_hours)
    if "initial_variance" not in estimates:
        raise ValueError(estimates["error"].iloc[-1])
    if parameter_targets:
        # Shift before dropping failed fits so the horizon stays in calendar days.
        future = estimates[list(HestonParameters.__annotations__)].shift(-horizon_days)
        estimates = estimates.join(future.add_prefix("future_"))
    estimates = estimates.iloc[:-horizon_days].copy()
    if estimates["initial_variance"].isna().all():
        raise ValueError("No valid Heston fits. Try a longer window or a different variance block.")

    estimates["spot_price"] = prices
    if parameter_targets:
        return estimates

    years = horizon_days / 365
    estimates["heston"] = expected_integrated_variance(estimates.initial_variance, estimates.mean_reversion_speed, estimates.long_run_variance, years)
    estimates["persistence"] = estimates.initial_variance * years
    # Only the score uses future returns. Each origin's price and fit are already fixed.
    estimates["realized"] = log_returns.pow(2).rolling(horizon).sum().shift(-horizon)
    return estimates
