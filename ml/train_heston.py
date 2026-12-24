"""Compare forecasts of accumulated variance or future Heston parameters on the same historical dates."""

import numpy as np
import pandas as pd

from ml.models import fit_models
from options.heston.parameters import HestonParameters


FEATURES = list(HestonParameters.__annotations__)


def split_history(estimates, horizon_days, test_days, targets, model_names):
    valid = estimates.dropna(subset=FEATURES + targets)
    test_start = estimates.index[-1] - pd.Timedelta(days=test_days - 1)
    train = valid[valid.index + pd.Timedelta(days=horizon_days) <= test_start]
    test = valid[valid.index >= test_start]
    if test.empty:
        raise ValueError("No valid estimates on the selected test dates.")
    if model_names and len(train) < 2:
        raise ValueError("Too few completed training periods. Shorten the test period or estimation window.")

    return train, test


def compare_heston_forecasts(estimates, horizon_days, test_days, model_names=(), tree_max_depth=3):
    train, test = split_history(estimates, horizon_days, test_days, ["realized"], model_names)
    forecasts = test[["realized", "persistence", "heston"]].copy()
    predictions = fit_models(train, test, FEATURES, "realized", model_names, "heston", tree_max_depth)
    for name, values in predictions.items():
        forecasts[name] = values
    return forecasts


def forecast_heston_parameters(estimates, horizon_days, test_days, model_names, tree_max_depth=3):
    """Forecast the five estimates at expiry using the five estimates at each origin."""
    targets = [f"future_{name}" for name in FEATURES]
    train, test = split_history(estimates, horizon_days, test_days, targets, model_names)
    actual = test[targets].copy()
    actual.columns = FEATURES
    forecasts = {"Persistence": test[FEATURES]}

    # Log positive quantities and use Fisher's transform for correlation.
    positive = targets[:-1]
    correlation = targets[-1]
    train = train.copy()
    train[positive] = np.log(train[positive].clip(lower=1e-12))
    train[correlation] = np.arctanh(train[correlation].clip(-0.999999, 0.999999))
    predictions = fit_models(train, test, FEATURES, targets, model_names, "heston", tree_max_depth)
    for name, values in predictions.items():
        predicted = pd.DataFrame(values, index=test.index, columns=targets)
        predicted[positive] = np.exp(predicted[positive])
        predicted[correlation] = np.tanh(predicted[correlation])
        predicted.columns = FEATURES
        forecasts[name] = predicted
    return actual, forecasts
