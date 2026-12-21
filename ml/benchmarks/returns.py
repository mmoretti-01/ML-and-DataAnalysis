"""Benchmarks for percentage return predictions."""

import numpy as np
from sklearn.metrics import mean_absolute_error


def return_baseline_scores(train, test, target):
    median_predictions = np.full(len(test), train[target].median())
    zero_predictions = np.zeros(len(test))
    return {
        "Median return baseline MAE (%)": mean_absolute_error(test[target], median_predictions) * 100,
        "Zero return baseline MAE (%)": mean_absolute_error(test[target], zero_predictions) * 100,
    }
