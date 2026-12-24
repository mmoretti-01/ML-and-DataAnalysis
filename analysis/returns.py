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


#Similar shift as above, here using horizin instead of one unit. Comparison determines price up 1 or price down 0.
def forward_direction(prices, horizon=15):
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 1:
        raise ValueError("prices must be a one-dimensional sequence")
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")

    start = prices[:-horizon]
    future = prices[horizon:]
    valid = np.array(
        [
            np.all(np.isfinite(window)) and np.all(window > 0)
            for window in (prices[i : i + horizon + 1] for i in range(len(start)))
        ],
        dtype=bool,
    )
    labels = np.full(len(start), np.nan, dtype=float)
    labels[valid] = (future[valid] > start[valid]).astype(float)
    return labels
