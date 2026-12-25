"""Payoffs per unit at expiry, before premiums and trading costs."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class EuropeanCall:
    strike: float
    expiry: datetime

    def payoff(self, spot):
        return max(spot - self.strike, 0.0)


@dataclass(frozen=True)
class EuropeanPut:
    strike: float
    expiry: datetime

    def payoff(self, spot):
        return max(self.strike - spot, 0.0)


@dataclass(frozen=True)
class Underlying:
    ticker: str

    def payoff(self, spot):
        return spot
