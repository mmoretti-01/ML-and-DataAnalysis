"""Black-Scholes pricing and implied-volatility calculations."""

import math


def normal_cdf(value):
    return (1 + math.erf(value / math.sqrt(2))) / 2


def d1_d2(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility):
    volatility_time = volatility * math.sqrt(time_to_expiry)
    d1 = (math.log(spot_price / strike_price) + (risk_free_rate + volatility**2 / 2) * time_to_expiry) / volatility_time
    return d1, d1 - volatility_time


def call_price(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility):
    d1, d2 = d1_d2(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility)
    return spot_price * normal_cdf(d1) - strike_price * math.exp(-risk_free_rate * time_to_expiry) * normal_cdf(d2)


def put_price(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility):
    d1, d2 = d1_d2(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility)
    discounted_strike = strike_price * math.exp(-risk_free_rate * time_to_expiry)
    return discounted_strike * normal_cdf(-d2) - spot_price * normal_cdf(-d1)


def implied_volatility(market_price, spot_price, strike_price, time_to_expiry, risk_free_rate, option_type="call"):
    """Find annualized volatility by bisection; assumes a valid call or put market price."""
    lower_volatility = 0.0
    upper_volatility = 5.0

    for _ in range(100):
        volatility = (lower_volatility + upper_volatility) / 2
        model_price = call_price(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility) if option_type == "call" else put_price(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility)
        if model_price < market_price:
            lower_volatility = volatility
        else:
            upper_volatility = volatility

    return (lower_volatility + upper_volatility) / 2
