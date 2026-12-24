import numpy as np
from cpp.bridge import rolling_correlation as cpp_rolling_correlation

#Checks array dimensions and chosen values before calling the linked cpp function.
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

    if len(first_returns) < window:
        return np.empty(0, dtype=float)

    return cpp_rolling_correlation(first_returns, second_returns, window)
