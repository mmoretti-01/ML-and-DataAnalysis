"""Historical Heston estimates from equally spaced crypto log returns."""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from options.heston.parameters import HestonParameters


def fit_variance_decay(variance, periods_per_year, max_lag_hours):
    """Fit A exp(-kappa * t) to positive lags, leaving the noisy zero lag out."""
    block_hours = 365 * 24 / periods_per_year
    max_lag = min(int(max_lag_hours / block_hours), len(variance) // 2)
    if max_lag < 3:
        raise ValueError("Use at least three lags and six variance blocks for the decay fit.")

    centered = variance - np.mean(variance)
    dispersion = np.mean(centered**2)
    if dispersion <= 0:
        raise ValueError("Constant block variance has no autocorrelation curve.")
    lags = np.arange(1, max_lag + 1)
    empirical = np.array([np.mean(centered[:-lag] * centered[lag:]) / dispersion for lag in lags])
    hours = lags * block_hours

    # Fit the decay per hour, then convert it to the annual rate used by Heston.
    def residuals(values):
        amplitude, decay = values
        return amplitude * np.exp(-decay * hours) - empirical

    fit = least_squares(residuals, [0.7, np.log(2) / 30], bounds=(0, np.inf))
    amplitude, decay = fit.x
    if not fit.success or np.any(fit.active_mask) or amplitude <= 0 or decay <= 0 or np.linalg.matrix_rank(fit.jac) < 2:
        raise ValueError("No identifiable positive exponential decay in this window.")
    rmse = np.sqrt(np.mean(fit.fun**2))
    return decay * 365 * 24, amplitude, rmse, tuple(empirical)


def _estimate_with_diagnostics(variance, returns, periods_per_year, max_lag_hours):
    variance = np.asarray(variance, dtype=float)
    returns = np.asarray(returns, dtype=float)
    if len(variance) < 3 or len(variance) != len(returns) or periods_per_year <= 0:
        raise ValueError("Provide at least three matching variance and return observations.")
    if not np.isfinite(variance).all() or not np.isfinite(returns).all() or np.any(variance < 0):
        raise ValueError("Check returns and variance for missing or invalid values.")

    kappa, amplitude, rmse, empirical = fit_variance_decay(variance, periods_per_year, max_lag_hours)
    theta = np.mean(variance)
    xi = np.sqrt(2 * kappa * np.var(variance) / theta)

    # Approximate the variance shock by removing the expected mean reversion.
    expected_variance = theta + np.exp(-kappa / periods_per_year) * (variance[:-1] - theta)
    shocks = variance[1:] - expected_variance
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.corrcoef(returns[1:], shocks)[0, 1]
    if not np.isfinite(rho):
        raise ValueError("Insufficient variation to estimate return and variance correlation.")
    parameters = HestonParameters(variance[-1], kappa, theta, xi, rho)
    diagnostics = {"decay_amplitude": amplitude, "decay_rmse": rmse, "autocorrelations": empirical}
    return parameters, diagnostics


def estimate_heston_parameters(variance, returns, periods_per_year, max_lag_hours=72):
    """Approximate the stationary CIR moments using annualized block variance."""
    parameters, _ = _estimate_with_diagnostics(variance, returns, periods_per_year, max_lag_hours)
    return parameters


def estimate_rolling_heston_parameters(log_returns, bars_per_day, window_days, block_hours=1, mode="rolling", max_lag_hours=72):
    """Estimate once per day. Expanding fits keep the first day fixed."""
    if mode not in ("rolling", "expanding") or window_days < 1:
        raise ValueError("Choose rolling or expanding estimation and a positive window.")
    if block_hours <= 0 or 24 % block_hours or bars_per_day % (24 // block_hours):
        raise ValueError("Variance blocks must contain whole candles and divide a day.")
    blocks_per_day = 24 // block_hours
    bars_per_block = bars_per_day // blocks_per_day
    if bars_per_block < 2:
        raise ValueError("Choose a variance block containing at least two returns.")

    # Align to the last close and discard only the incomplete first day.
    log_returns = pd.Series(log_returns, copy=False)
    complete = log_returns.iloc[len(log_returns) % bars_per_day:]
    if len(complete) < window_days * bars_per_day:
        raise ValueError("The archive is shorter than the estimation window.")
    blocks = complete.to_numpy().reshape(-1, bars_per_block)
    periods_per_year = 365 * blocks_per_day
    variance = np.sum(blocks**2, axis=1) * periods_per_year
    returns = np.sum(blocks, axis=1)
    window = window_days * blocks_per_day
    rows = []
    for end in range(window, len(variance) + 1, blocks_per_day):
        start = end - window if mode == "rolling" else 0
        timestamp = complete.index[end * bars_per_block - 1]
        row = {"timestamp": timestamp, "history_days": (end - start) // blocks_per_day}
        try:
            parameters, diagnostics = _estimate_with_diagnostics(variance[start:end], returns[start:end], periods_per_year, max_lag_hours)
            half_life = 365 * np.log(2) / parameters.mean_reversion_speed
            row.update(diagnostics)
            row.update(vars(parameters), half_life_days=half_life, observed_half_lives=row["history_days"] / half_life)
        except ValueError as error:
            row["error"] = str(error)
        rows.append(row)
    return pd.DataFrame(rows).set_index("timestamp")
