"""Shared settings for the ML scripts and app."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ForecastSettings:
    ticker: str
    task: str
    horizon: int  # Bars ahead
    window: int = 30  # Bars of feature history
    features: tuple[str, ...] = ("simple_return", "rolling_volatility")
    har_windows_days: tuple[int, ...] = (1, 7, 30)
    kou_window_days: int = 30
    kou_step_days: int = 1
    kou_sample_bars: int = 1


@dataclass(frozen=True)
class ValidationSettings:
    test_days: int = 1
    validation_folds: int = 1
    final_test_days: int = 1


@dataclass(frozen=True)
class ModelSettings:
    names: tuple[str, ...] = ("decision_tree",)
    tree_max_depth: int = 3
