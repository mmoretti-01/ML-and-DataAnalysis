import numpy as np


def rolling_correlation(first_returns, second_returns, window):
    """Calculate trailing Pearson correlation over paired return windows.

    Output item ``i`` uses both inputs at ``i:i + window`` and is aligned to
    the last return in that window. Missing values or a constant window yield
    NaN, rather than silently dropping observations from that window.
    """
    first_returns = np.asarray(first_returns, dtype=float)
    second_returns = np.asarray(second_returns, dtype=float)
    if first_returns.ndim != 1 or second_returns.ndim != 1:
        raise ValueError("return inputs must be one-dimensional sequences")
    if len(first_returns) != len(second_returns):
        raise ValueError("return inputs must have the same length")
    if not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer of at least 2")

    correlations = []
    for start in range(len(first_returns) - window + 1):
        first_window = first_returns[start : start + window]
        second_window = second_returns[start : start + window]

        if not np.all(np.isfinite(first_window)) or not np.all(np.isfinite(second_window)):
            correlations.append(np.nan)
        elif np.std(first_window) == 0 or np.std(second_window) == 0:
            correlations.append(np.nan)
        else:
            correlations.append(np.corrcoef(first_window, second_window)[0, 1])

    return np.asarray(correlations)
