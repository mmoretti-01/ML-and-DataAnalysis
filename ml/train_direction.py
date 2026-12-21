"""Train and evaluate the direction classifiers."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from ml.benchmarks.direction import majority_direction_accuracy


def train_direction(train, test, features, target, model_names, tree_max_depth, har_features=()):
    models = {"logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), "decision_tree": DecisionTreeClassifier(max_depth=tree_max_depth, random_state=0)}
    scores = {"Majority direction baseline accuracy": majority_direction_accuracy(train, test, target)}
    for model_name in model_names:
        model = models[model_name]
        model.fit(train[features], train[target].astype(int))
        predictions = model.predict(test[features])
        model_label = model_name.replace("_", " ").title()
        scores[f"{model_label} accuracy"] = accuracy_score(test[target], predictions)
    return scores
