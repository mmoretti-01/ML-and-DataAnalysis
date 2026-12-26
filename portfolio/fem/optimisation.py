"""Maximise expected profit under a payoff norm or trading limits."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat, eye, vstack
from scipy.sparse.linalg import spsolve


def optimal_weights(basis, e, R):
    """Maximise expected profit for unit hat profits e and an L² norm limit R."""
    if R < 0:
        raise ValueError("The norm limit must be nonnegative.")

    # Avoid scaling numerical noise into a full position when forecasts match.
    if R == 0 or np.allclose(e, 0, atol=1e-12):
        return np.zeros_like(e, dtype=float)

    direction = spsolve(basis.M, e)
    return R * direction / basis.norm(direction)


def constrained_weights(basis, edge, unit_costs, max_quantity, max_loss, premiums=None, max_purchase=None):
    """Limit call quantities, expiry loss and optionally premiums spent on long calls."""
    if max_quantity < 0 or max_loss < 0 or (max_purchase is not None and max_purchase < 0):
        raise ValueError("Trading limits must be nonnegative.")
    if max_quantity == 0 or np.allclose(edge, 0, atol=1e-12):
        return np.zeros_like(edge, dtype=float)

    # Both long and short calls must respect the same per-strike limit.
    quantities = vstack([basis.B, -basis.B])

    # Loss is entry cost minus height at each node. Both tails have height zero.
    losses = np.vstack([unit_costs - np.eye(len(edge)), unit_costs])
    A = vstack([quantities, losses])
    b = np.r_[np.full(quantities.shape[0], max_quantity), np.full(losses.shape[0], max_loss)]

    # linprog minimises, and the payoff heights may be negative.
    objective = -np.asarray(edge)
    bounds = [(None, None)] * len(edge)
    if max_purchase is not None:
        if premiums is None:
            raise ValueError("A purchase budget requires call premiums at every strike.")
        # Add one nonnegative variable per strike. Bw <= buys and premiums @ buys <= budget.
        n = len(premiums)
        A = bmat([[A, None], [basis.B, -eye(n)], [None, np.atleast_2d(premiums)]])
        b = np.r_[b, np.zeros(n), max_purchase]
        objective = np.r_[objective, np.zeros(n)]
        bounds += [(0, None)] * n

    result = linprog(objective, A_ub=A, b_ub=b, bounds=bounds)
    if not result.success:
        raise ValueError(result.message)
    return result.x[:len(edge)]
