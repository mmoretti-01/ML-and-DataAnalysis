"""Plot functions and the named plot registry."""

from .functions import (
    compare_stocks,
    plot_features,
    plot_high_low,
    plot_high_low_range,
    plot_returns,
    plot_rolling_correlation,
    plot_stock,
    plot_volatility,
)


# Use names as stable selectors instead of numeric list positions.
PLOT_FUNCTIONS = {
    "plot_features": plot_features,
    "plot_stock": plot_stock,
    "compare_stocks": compare_stocks,
    "plot_high_low": plot_high_low,
    "plot_high_low_range": plot_high_low_range,
    "plot_returns": plot_returns,
    "plot_rolling_correlation": plot_rolling_correlation,
    "plot_volatility": plot_volatility,
}

__all__ = [
    "PLOT_FUNCTIONS",
    "compare_stocks",
    "plot_features",
    "plot_high_low",
    "plot_high_low_range",
    "plot_returns",
    "plot_rolling_correlation",
    "plot_stock",
    "plot_volatility",
]
