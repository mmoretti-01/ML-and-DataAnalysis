"""Parameters for the Heston variance process."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HestonParameters:
    initial_variance: float
    mean_reversion_speed: float
    long_run_variance: float
    volatility_of_variance: float
    price_variance_correlation: float
