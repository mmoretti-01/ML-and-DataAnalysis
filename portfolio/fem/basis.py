"""Piecewise linear payoffs on equally spaced strikes."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import diags


@dataclass(frozen=True)
class PayoffBasis:
    minimum_strike: float
    maximum_strike: float
    elements: int

    def __post_init__(self):
        if self.elements < 2 or self.maximum_strike <= self.minimum_strike:
            raise ValueError("Choose increasing strike bounds and at least two elements.")

    @property
    def h(self):
        return (self.maximum_strike - self.minimum_strike) / self.elements

    @property
    def strikes(self):
        return np.linspace(self.minimum_strike, self.maximum_strike, self.elements + 1)

    @property
    def centres(self):
        return self.strikes[1:-1]

    @cached_property
    def B(self):
        """Map interior payoff heights to call quantities at all strikes."""
        n = self.elements
        return diags([1, -2, 1], [0, -1, -2], shape=(n + 1, n - 1), format="csr", dtype=float) / self.h

    @cached_property
    def M(self):
        """Mass matrix of the overlapping unit hats."""
        n = self.elements - 1
        return diags([1, 4, 1], [-1, 0, 1], shape=(n, n), format="csr", dtype=float) * self.h / 6

    def norm(self, weights):
        """L² norm of the gross payoff over the strike grid."""
        return np.sqrt(weights @ (self.M @ weights))

    def hat(self, spot, centre):
        return np.maximum(1 - np.abs(np.asarray(spot) - centre) / self.h, 0)

    def payoff(self, spot, weights):
        """Interpolate signed payoff heights with zero at and beyond both boundaries."""
        return np.interp(spot, self.strikes, [0, *weights, 0])
