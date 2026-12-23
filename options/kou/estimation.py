"""Estimate current Kou parameters from historical log returns."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import exponnorm, norm


@dataclass(frozen=True)
class KouParameters:
    annual_drift: float
    annual_diffusion_volatility: float
    annual_jump_intensity: float
    upward_jump_probability: float
    upward_jump_rate: float
    downward_jump_rate: float


def _negative_log_likelihood(parameters, returns, periods_per_year):
    annual_drift, annual_volatility, annual_jump_intensity, upward_probability, upward_rate, downward_rate = parameters
    interval = 1 / periods_per_year
    jump_rate = annual_jump_intensity * interval
    mean = annual_drift * interval
    scale = annual_volatility * np.sqrt(interval)
    log_no_jump = -np.log1p(jump_rate) + norm.logpdf(returns, loc=mean, scale=scale)
    log_up_jump = np.log(jump_rate) - np.log1p(jump_rate) + np.log(upward_probability) + exponnorm.logpdf(returns, K=1 / (upward_rate * scale), loc=mean, scale=scale)
    log_down_jump = np.log(jump_rate) - np.log1p(jump_rate) + np.log1p(-upward_probability) + exponnorm.logpdf(2 * mean - returns, K=1 / (downward_rate * scale), loc=mean, scale=scale)
    return -np.sum(logsumexp(np.vstack((log_no_jump, log_up_jump, log_down_jump)), axis=0))


def estimate_kou_parameters(log_returns, periods_per_year):
    """Fit one current parameter set; likelihood conditions on zero or one jump per bar."""
    log_returns = np.asarray(log_returns, dtype=float)
    bar_volatility = np.std(log_returns, ddof=1)
    initial_rate = min(10000, max(1.01, 1 / (5 * bar_volatility)))
    initial_parameters = (np.mean(log_returns) * periods_per_year, bar_volatility * np.sqrt(periods_per_year) * 0.8, 10.0, 0.5, initial_rate, initial_rate)
    bounds = ((-20, 20), (1e-4, 10), (1e-4, 5000), (1e-4, 0.9999), (1.0001, 10000), (1e-4, 10000))
    fit = minimize(_negative_log_likelihood, initial_parameters, args=(log_returns, periods_per_year), method="L-BFGS-B", bounds=bounds)
    annual_drift, annual_volatility, annual_jump_intensity, upward_probability, upward_rate, downward_rate = fit.x
    return KouParameters(annual_drift, annual_volatility, annual_jump_intensity, upward_probability, upward_rate, downward_rate)


def estimate_rolling_kou_parameters(log_returns, periods_per_year, window, step=1):
    """Estimate Kou parameters on trailing windows, moving forward by step bars."""
    log_returns = pd.Series(log_returns, copy=False)
    window_ends = range(window - 1, len(log_returns), step)
    estimates = [estimate_kou_parameters(log_returns.iloc[end - window + 1:end + 1], periods_per_year).__dict__ for end in window_ends]
    window_ends = log_returns.index[window - 1::step]
    return pd.DataFrame(estimates, index=window_ends)
