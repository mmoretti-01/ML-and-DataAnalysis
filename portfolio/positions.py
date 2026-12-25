"""Position payoffs and profit at expiry, before fees and financing."""

from dataclasses import dataclass
from typing import Union

from .instruments import EuropeanCall, EuropeanPut, Underlying


@dataclass(frozen=True)
class Position:
    instrument: Union[EuropeanCall, EuropeanPut, Underlying]
    quantity: float  # Positive for long, negative for short
    premium: float  # Entry price per unit, positive for both sides

    def payoff(self, spot):
        return self.quantity * self.instrument.payoff(spot)

    def pnl(self, spot):
        return self.payoff(spot) - self.quantity * self.premium
