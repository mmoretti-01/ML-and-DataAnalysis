"""Replicate a piecewise linear payoff with European calls."""

from ..instruments import EuropeanCall
from ..portfolio import Portfolio
from ..positions import Position


def replicate_portfolio(basis, weights, expiry, premiums):
    """Supply one call premium per strike, in ascending strike order."""
    strikes = basis.strikes
    if len(premiums) != len(strikes):
        raise ValueError("Provide one call premium per strike, including both endpoints.")

    quantities = basis.B @ weights
    portfolio = Portfolio()
    for strike, quantity, premium in zip(strikes, quantities, premiums):
        if quantity != 0:
            portfolio.add(Position(EuropeanCall(strike, expiry), quantity, premium))
    return portfolio
