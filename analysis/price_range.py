import numpy as np


def high_low_range(high, low):
    """Calculate each interval's High minus Low price range."""
    return np.asarray(high) - np.asarray(low)
