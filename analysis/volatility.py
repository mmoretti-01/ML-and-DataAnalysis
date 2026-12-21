import numpy as np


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

    return np.array([
        np.std(values, ddof=1) if np.all(np.isfinite(values)) else np.nan
        for values in (returns[start : start + window] for start in range(len(returns) - window + 1))
    ])


def rolling_semivolatility(returns, window, direction):
    """Calculate trailing upside or downside RMS return for each window.

    Output item ``i`` uses returns ``i:i + window`` and is aligned to the
    last return in that window. A window containing a missing value is NaN.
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

    return np.array([
        np.sqrt(np.mean(values**2)) if np.all(np.isfinite(values)) else np.nan
        for values in (returns[start : start + window] for start in range(len(returns) - window + 1))
    ])
