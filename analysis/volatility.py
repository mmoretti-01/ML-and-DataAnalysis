import numpy as np
from cpp.bridge import rolling_semivolatility as cpp_rolling_semivolatility
from cpp.bridge import rolling_volatility as cpp_rolling_volatility

#Checks array dimension and selected values passing them to the linked cpp function.
def rolling_volatility(returns, window):
    """Calculate trailing sample standard deviation for each return window.

    Output item ``i`` uses returns ``i:i + window`` and is aligned to the
    last return in that window. A window containing a missing value is NaN.
    """
    returns = np.asarray(returns, dtype=float)
    if returns.ndim != 1:
        raise ValueError("returns must be a one-dimensional sequence")
    if not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer of at least 2")
    if len(returns) < window:
        return np.empty(0, dtype=float)

    return cpp_rolling_volatility(returns, window)


def rolling_semivolatility(returns, window, direction):
    """Calculate trailing upside or downside RMS return for each finite window.

    Output item ``i`` uses returns ``i:i + window`` and is aligned to the
    last return in that window.
    """
    returns = np.asarray(returns, dtype=float)
    if returns.ndim != 1:
        raise ValueError("returns must be a one-dimensional sequence")
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer")
    if direction not in ("positive", "negative"):
        raise ValueError("direction must be 'positive' or 'negative'")
    if len(returns) < window:
        return np.empty(0, dtype=float)

    if direction == "positive":
        returns = np.maximum(returns, 0)
    else:
        returns = np.minimum(returns, 0)

    return cpp_rolling_semivolatility(returns, window, direction)
