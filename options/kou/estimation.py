"""Estimate current Kou parameters from historical log returns."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erfcx, log_ndtr


@dataclass(frozen=True)
class KouParameters:
    annual_drift: float
    annual_diffusion_volatility: float
    annual_jump_intensity: float
    upward_jump_probability: float
    upward_jump_rate: float
    downward_jump_rate: float


def _jump_terms(z, rate, scale):
    """Gaussian plus an exponential jump. Negate z for downward jumps."""
    width = rate * scale
    shifted = z - width
    # For very small jumps, use the scaled normal tail to avoid cancellation.
    if width > 8 and shifted.max() <= 0:
        tail = erfcx(-shifted / np.sqrt(2))
        log_density = np.log(rate / 2) - 0.5 * z**2 + np.log(tail)
        slope = np.sqrt(2 / np.pi) / tail
        return log_density, slope
    log_cdf = log_ndtr(shifted)
    log_density = np.log(rate) - width * z + 0.5 * width**2 + log_cdf
    # The derivative of log Φ(x) is the standard normal density divided by Φ(x).
    slope = np.exp(-0.5 * shifted**2 - 0.5 * np.log(2 * np.pi) - log_cdf)
    return log_density, slope


def _likelihood_and_gradient(parameters, returns, periods_per_year):
    """Negative log likelihood and derivatives in the optimizer's log units."""
    drift, volatility, intensity, probability, up_rate, down_rate = parameters
    scale = volatility / np.sqrt(periods_per_year)
    jump_odds = intensity / periods_per_year
    z = (returns - drift / periods_per_year) / scale
    normal = -0.5 * z**2 - np.log(scale * np.sqrt(2 * np.pi))
    up, up_slope = _jump_terms(z, up_rate, scale)
    down, down_slope = _jump_terms(-z, down_rate, scale)
    up += np.log(jump_odds * probability)
    down += np.log(jump_odds * (1 - probability))

    # Subtract the largest log density before exponentiating to avoid underflow.
    peak = np.maximum(normal, np.maximum(up, down))
    no_jump = np.exp(normal - peak)
    up_jump = np.exp(up - peak)
    down_jump = np.exp(down - peak)
    total = no_jump + up_jump + down_jump
    loss = len(z) * np.log1p(jump_odds) - np.sum(peak + np.log(total))

    # Weight each component's derivatives by its probability given the return.
    no_jump /= total
    up_jump /= total
    down_jump /= total
    a = up_rate * scale
    b = down_rate * scale
    d_drift = np.sum(no_jump * z + up_jump * (a - up_slope) - down_jump * (b - down_slope)) / (scale * periods_per_year)
    d_volatility = np.sum(no_jump * (z**2 - 1) + up_jump * (a**2 - (z + a) * up_slope) + down_jump * (b**2 - (b - z) * down_slope))
    d_intensity = np.sum(up_jump + down_jump) - len(z) * jump_odds / (1 + jump_odds)
    d_probability = np.sum(up_jump) / probability - np.sum(down_jump) / (1 - probability)
    d_up = np.sum(up_jump * (1 + a * (a - z - up_slope)))
    d_down = np.sum(down_jump * (1 + b * (b + z - down_slope)))
    return loss, -np.array([d_drift, d_volatility, d_intensity, d_probability, d_up, d_down])


def _negative_log_likelihood(parameters, returns, periods_per_year):
    return _likelihood_and_gradient(parameters, returns, periods_per_year)[0]


# Drift can be negative. Optimize volatility, intensity and jump-size rates in log units.
BOUNDS = ((-20, 20), (1e-4, 10), (1e-4, 5000), (1e-4, 0.9999), (1.0001, 10000), (1e-4, 10000))
LOG_INDICES = [1, 2, 4, 5]


def _log_parameter_loss(values, returns, periods_per_year):
    parameters = values.copy()
    parameters[LOG_INDICES] = np.exp(values[LOG_INDICES])
    return _likelihood_and_gradient(parameters, returns, periods_per_year)


def estimate_kou_parameters(log_returns, periods_per_year):
    """Fit the zero-or-one-jump likelihood from two different starting points."""
    returns = np.asarray(log_returns, dtype=float)
    if len(returns) < 2 or not np.isfinite(returns).all() or np.std(returns) == 0:
        raise ValueError("Kou needs finite returns with nonzero variation.")
    bar_volatility = np.std(returns, ddof=1)
    annual_volatility = bar_volatility * np.sqrt(periods_per_year)
    drift = np.mean(returns) * periods_per_year
    bounds = np.array(BOUNDS, dtype=float)
    bounds[LOG_INDICES] = np.log(bounds[LOG_INDICES])

    # Try rare large jumps and more frequent small jumps. Keep the best converged fit.
    fits = []
    for intensity, jump_size in [(10, 5 * bar_volatility), (1000, 2 * bar_volatility)]:
        initial = np.array([drift, 0.8 * annual_volatility, intensity, 0.5, 1 / jump_size, 1 / jump_size])
        initial[LOG_INDICES] = np.log(initial[LOG_INDICES])
        fit = minimize(_log_parameter_loss, initial, args=(returns, periods_per_year), method="L-BFGS-B", jac=True, bounds=bounds)
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
    if not fits:
        raise RuntimeError(f"Neither Kou fit converged. Last optimizer message: {fit.message}")
    best = min(fits, key=lambda fit: fit.fun)
    parameters = best.x.copy()
    parameters[LOG_INDICES] = np.exp(parameters[LOG_INDICES])
    return KouParameters(*np.clip(parameters, *np.array(BOUNDS).T))


def boundary_counts(estimates):
    """Count estimates close to each lower or upper limit."""
    counts = {}
    for name, (lower, upper) in zip(KouParameters.__annotations__, BOUNDS):
        values = estimates[name]
        for limit in (lower, upper):
            count = np.isclose(values, limit).sum()
            if count:
                counts[f"{name} at {limit:g}"] = int(count)
    return counts


@lru_cache(maxsize=3)
def _rolling_fits(return_bytes, periods_per_year, window, step):
    """Reuse the last three sets of fits when only the ML settings change."""
    returns = np.frombuffer(return_bytes, dtype=np.float64)
    ends = range(window, len(returns) + 1, step)
    return tuple(estimate_kou_parameters(returns[end - window:end], periods_per_year) for end in ends)


def estimate_rolling_kou_parameters(log_returns, periods_per_year, window, step=1):
    """Estimate Kou parameters on trailing windows, moving forward by step bars."""
    log_returns = pd.Series(log_returns, copy=False)
    return_bytes = log_returns.to_numpy(dtype=np.float64).tobytes()
    estimates = _rolling_fits(return_bytes, periods_per_year, window, step)
    return pd.DataFrame([vars(fit) for fit in estimates], index=log_returns.index[window - 1::step])
