"""Benchmarks for up/down direction predictions."""

import numpy as np
from sklearn.metrics import accuracy_score


def majority_direction_accuracy(train, test, target):
    most_common_direction = train[target].mode().iloc[0]
    predictions = np.full(len(test), most_common_direction)
    return accuracy_score(test[target], predictions)
