import numpy as np

#Shifts array such that the same index relates the values used for returns. Determines simple returns.
def simple_returns(prices):
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 1:
        raise ValueError("prices must be a one-dimensional sequence")

    previous = prices[:-1]
    current = prices[1:]
    valid = np.isfinite(previous) & np.isfinite(current) & (previous > 0) & (current > 0)
    result = np.full(len(previous), np.nan, dtype=float)
    result[valid] = current[valid] / previous[valid] - 1
    return result


def forward_direction(prices, horizon=15):
    """Return 1 for an increase, 0 otherwise, and NaN for invalid price windows."""
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 1:
        raise ValueError("prices must be a one-dimensional sequence")
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")

    labels = (prices[horizon:] > prices[:-horizon]).astype(float)
    invalid = ~np.isfinite(prices) | (prices <= 0)
    if invalid.any():
        # Count invalid prices in each window, including both endpoints.
        window = horizon + 1
        counts = np.r_[0, np.cumsum(invalid)]
        labels[counts[window:] > counts[:-window]] = np.nan
    return labels
