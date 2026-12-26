"""Expected payoffs and profit at expiration under a continuous price distribution."""

import numpy as np
from scipy.integrate import quad


def expected_payoffs(basis, distribution, points=()):
    """Compute one expected unit payoff per interior strike."""
    def expectation(centre):
        def integrand(spot):
            return basis.hat(spot, centre) * distribution.pdf(spot)

        # Each hat is zero outside its neighbours and changes slope at its centre.
        low, high = centre - basis.h, centre + basis.h
        splits = [centre] + [s for s in points if low < s < high]
        return quad(integrand, low, high, points=splits)[0]

    return np.array([expectation(centre) for centre in basis.centres])


def expected_profit(basis, weights, premiums, g):
    """Reuse the expected unit payoffs g and deduct the entry cost once."""
    return weights @ (g - basis.B.T @ premiums)
