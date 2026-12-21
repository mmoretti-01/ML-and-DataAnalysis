import numpy as np


def simple_returns(prices):
    """Return consecutive simple returns, aligned to the later price.

    The result has one fewer item than ``prices``. Its item at index ``i`` is
    the return from ``prices[i]`` to ``prices[i + 1]``. Invalid or non-positive
    prices produce NaN so gaps do not become misleading returns.
    """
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
    """Label whether price is up after ``horizon`` observations.

    Labels align to the starting price: item ``i`` compares ``prices[i]``
    with ``prices[i + horizon]``. Returns 1 for up, 0 for flat/down, and NaN
    when any price in that interval is missing or invalid. The final
    ``horizon`` prices have no future label and are omitted.
    """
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
