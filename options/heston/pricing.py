"""European Heston prices by Fourier inversion of the log return distribution."""

import math
from cmath import exp, log, sqrt

from scipy.integrate import quad

from options.black_scholes import call_price
from options.heston.forecast import expected_integrated_variance


def characteristic_function(u, years, rate, parameters):
    """Risk-neutral characteristic function of log(S_T / S_0)."""
    kappa = parameters.mean_reversion_speed
    theta = parameters.long_run_variance
    xi = parameters.volatility_of_variance
    rho = parameters.price_variance_correlation
    b = kappa - rho * xi * 1j * u
    d = sqrt(b**2 + xi**2 * (u**2 + 1j * u))
    g = (b - d) / (b + d)
    decay = exp(-d * years)
    c = 1j * u * rate * years + kappa * theta / xi**2 * ((b - d) * years - 2 * log((1 - g * decay) / (1 - g)))
    loading = (b - d) / xi**2 * (1 - decay) / (1 - g * decay)
    return exp(c + loading * parameters.initial_variance)


def european_price(spot_price, strike_price, time_to_expiry, risk_free_rate, parameters, option_type="call"):
    """Use the half-unit Fourier shift for calls and put-call parity for puts."""
    if min(spot_price, strike_price, time_to_expiry) <= 0 or option_type not in ("call", "put"):
        raise ValueError("Choose positive prices, a positive maturity and a call or put.")
    if min(parameters.initial_variance, parameters.volatility_of_variance) < 0 or min(parameters.mean_reversion_speed, parameters.long_run_variance) <= 0 or abs(parameters.price_variance_correlation) > 1:
        raise ValueError("Invalid Heston variance parameters or correlation.")
    discounted_strike = strike_price * math.exp(-risk_free_rate * time_to_expiry)
    if parameters.volatility_of_variance < 1e-5:
        total = expected_integrated_variance(parameters.initial_variance, parameters.mean_reversion_speed, parameters.long_run_variance, time_to_expiry)
        call = call_price(spot_price, strike_price, time_to_expiry, risk_free_rate, math.sqrt(total / time_to_expiry))
        return call if option_type == "call" else call - spot_price + discounted_strike
    log_moneyness = math.log(spot_price / strike_price)

    def integrand(u):
        transform = characteristic_function(u - 0.5j, time_to_expiry, risk_free_rate, parameters)
        return (exp(1j * u * log_moneyness) * transform).real / (u**2 + 0.25)

    integral, error = quad(integrand, 0, math.inf, limit=500, epsabs=1e-9, epsrel=1e-9)
    call = spot_price - math.exp(-risk_free_rate * time_to_expiry) * math.sqrt(spot_price * strike_price) * integral / math.pi
    if not math.isfinite(call) or error > 1e-6 or call < max(0, spot_price - discounted_strike) - 1e-7 * spot_price or call > spot_price:
        raise ValueError("Heston integration was unreliable for these inputs.")
    call = max(call, 0, spot_price - discounted_strike)
    return call if option_type == "call" else call - spot_price + discounted_strike
