"""Benchmarks for future realized volatility predictions."""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def persistence_volatility_mae(test, target):
    return mean_absolute_error(test[target], test["past_realized_volatility"])


def har_rv_mae(train, test, target, features):
    """Fit HAR-RV in log volatility, then return its test MAE."""
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(np.log(train[features]), np.log(train[target]))
    predictions = np.exp(model.predict(np.log(test[features])))
    return mean_absolute_error(test[target], predictions)
