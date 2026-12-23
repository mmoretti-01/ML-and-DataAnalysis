"""European Kou prices from the Hh series, with deterministic Fourier fallback."""

import math
from cmath import exp as complex_exp

from scipy.integrate import quad
from scipy.special import comb
from scipy.stats import norm, poisson


def hh_values(maximum_order, value):
    values = {-1: math.exp(-value**2 / 2), 0: math.sqrt(2 * math.pi) * norm.cdf(-value)}
    for order in range(1, maximum_order + 1):
        values[order] = (values[order - 2] - value * values[order - 1]) / order
    return values


def integral_i(order, start, alpha, beta, delta):
    hh = hh_values(order, beta * start - delta)
    total = sum((beta / alpha) ** (order - index) * hh[index] for index in range(order + 1))
    first_term = -math.exp(alpha * start) * total / alpha
    exponential = math.exp(alpha * delta / beta + alpha**2 / (2 * beta**2))
    if beta > 0:
        final_term = (beta / alpha) ** (order + 1) * math.sqrt(2 * math.pi) / beta * exponential * norm.cdf(-beta * start + delta + alpha / beta)
    else:
        final_term = -(beta / alpha) ** (order + 1) * math.sqrt(2 * math.pi) / beta * exponential * norm.cdf(beta * start - delta - alpha / beta)
    return first_term + final_term


def positive_jump_weight(jump_count, remaining_positive, probability, upward_rate, downward_rate):
    if remaining_positive == jump_count:
        return probability**jump_count
    total = 0.0
    for positive_count in range(remaining_positive, jump_count):
        total += comb(jump_count - remaining_positive - 1, positive_count - remaining_positive) * comb(jump_count, positive_count) * (upward_rate / (upward_rate + downward_rate)) ** (positive_count - remaining_positive) * (downward_rate / (upward_rate + downward_rate)) ** (jump_count - positive_count) * probability**positive_count * (1 - probability) ** (jump_count - positive_count)
    return total


def negative_jump_weight(jump_count, remaining_negative, probability, upward_rate, downward_rate):
    if remaining_negative == jump_count:
        return (1 - probability)**jump_count
    total = 0.0
    for negative_count in range(remaining_negative, jump_count):
        total += comb(jump_count - remaining_negative - 1, negative_count - remaining_negative) * comb(jump_count, negative_count) * (upward_rate / (upward_rate + downward_rate)) ** (jump_count - negative_count) * (downward_rate / (upward_rate + downward_rate)) ** (negative_count - remaining_negative) * probability ** (jump_count - negative_count) * (1 - probability) ** negative_count
    return total


def kou_tail_probability(threshold, time_to_expiry, drift, volatility, jump_intensity, upward_probability, upward_rate, downward_rate):
    diffusion_scale = volatility * math.sqrt(time_to_expiry)
    expected_jumps = jump_intensity * time_to_expiry
    maximum_jumps = int(poisson.ppf(1 - 1e-12, expected_jumps))
    poisson_weights = poisson.pmf(range(maximum_jumps + 1), expected_jumps)
    tail_probability = poisson_weights[0] * norm.cdf(-(threshold - drift * time_to_expiry) / diffusion_scale)

    for jump_count in range(1, maximum_jumps + 1):
        positive_total = 0.0
        negative_total = 0.0
        for remaining_jumps in range(1, jump_count + 1):
            positive_total += positive_jump_weight(jump_count, remaining_jumps, upward_probability, upward_rate, downward_rate) * (diffusion_scale * upward_rate) ** remaining_jumps * integral_i(remaining_jumps - 1, threshold - drift * time_to_expiry, -upward_rate, -1 / diffusion_scale, -volatility * upward_rate * math.sqrt(time_to_expiry))
            negative_total += negative_jump_weight(jump_count, remaining_jumps, upward_probability, upward_rate, downward_rate) * (diffusion_scale * downward_rate) ** remaining_jumps * integral_i(remaining_jumps - 1, threshold - drift * time_to_expiry, downward_rate, 1 / diffusion_scale, -volatility * downward_rate * math.sqrt(time_to_expiry))
        positive_total *= math.exp((volatility * upward_rate) ** 2 * time_to_expiry / 2) / (volatility * math.sqrt(2 * math.pi * time_to_expiry))
        negative_total *= math.exp((volatility * downward_rate) ** 2 * time_to_expiry / 2) / (volatility * math.sqrt(2 * math.pi * time_to_expiry))
        tail_probability += poisson_weights[jump_count] * (positive_total + negative_total)

    return tail_probability


def fourier_tail_probability(threshold, time_to_expiry, risk_free_rate, volatility, jump_intensity, upward_probability, upward_rate, downward_rate, share_measure=False):
    expected_jump_return = upward_probability * upward_rate / (upward_rate - 1) + (1 - upward_probability) * downward_rate / (downward_rate + 1) - 1
    drift = risk_free_rate - volatility**2 / 2 - jump_intensity * expected_jump_return

    def integrand(frequency):
        argument = frequency - 1j if share_measure else frequency
        jump_transform = upward_probability * upward_rate / (upward_rate - 1j * argument) + (1 - upward_probability) * downward_rate / (downward_rate + 1j * argument)
        characteristic_function = complex_exp(time_to_expiry * (1j * argument * drift - volatility**2 * argument**2 / 2 + jump_intensity * (jump_transform - 1)))
        if share_measure:
            characteristic_function *= math.exp(-risk_free_rate * time_to_expiry)
        return (complex_exp(-1j * frequency * threshold) * characteristic_function).imag / frequency if frequency else 0.0

    integral = quad(integrand, 0, math.inf, epsabs=1e-9, limit=300)[0]
    return 0.5 + integral / math.pi


def european_price(spot_price, strike_price, time_to_expiry, risk_free_rate, parameters, option_type="call"):
    """Price a European option with Kou's deterministic Hh-series formula."""
    volatility = parameters.annual_diffusion_volatility
    jump_intensity = parameters.annual_jump_intensity
    upward_probability = parameters.upward_jump_probability
    upward_rate = parameters.upward_jump_rate
    downward_rate = parameters.downward_jump_rate
    if jump_intensity * time_to_expiry > 8 or upward_rate < 1.05 or downward_rate < 0.05:
        call_probability = fourier_tail_probability(math.log(strike_price / spot_price), time_to_expiry, risk_free_rate, volatility, jump_intensity, upward_probability, upward_rate, downward_rate, share_measure=True)
        exercise_probability = fourier_tail_probability(math.log(strike_price / spot_price), time_to_expiry, risk_free_rate, volatility, jump_intensity, upward_probability, upward_rate, downward_rate)
        call_price = spot_price * call_probability - strike_price * math.exp(-risk_free_rate * time_to_expiry) * exercise_probability
        return call_price - spot_price + strike_price * math.exp(-risk_free_rate * time_to_expiry) if option_type == "put" else call_price
    expected_jump_return = upward_probability * upward_rate / (upward_rate - 1) + (1 - upward_probability) * downward_rate / (downward_rate + 1) - 1
    threshold = math.log(strike_price / spot_price)
    risk_neutral_drift = risk_free_rate - volatility**2 / 2 - jump_intensity * expected_jump_return
    share_probability = upward_probability * upward_rate / ((1 + expected_jump_return) * (upward_rate - 1))
    share_jump_intensity = jump_intensity * (1 + expected_jump_return)
    share_upward_rate = upward_rate - 1
    share_downward_rate = downward_rate + 1
    call_price = spot_price * kou_tail_probability(threshold, time_to_expiry, risk_free_rate + volatility**2 / 2 - jump_intensity * expected_jump_return, volatility, share_jump_intensity, share_probability, share_upward_rate, share_downward_rate)
    call_price -= strike_price * math.exp(-risk_free_rate * time_to_expiry) * kou_tail_probability(threshold, time_to_expiry, risk_neutral_drift, volatility, jump_intensity, upward_probability, upward_rate, downward_rate)
    if option_type == "put":
        return call_price - spot_price + strike_price * math.exp(-risk_free_rate * time_to_expiry)
    return call_price
