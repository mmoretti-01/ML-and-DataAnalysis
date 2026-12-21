"""Train and evaluate the direction classifiers."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def train_direction(train, test, features, target, model_names, tree_max_depth):
    models = {"logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), "decision_tree": DecisionTreeClassifier(max_depth=tree_max_depth, random_state=0)}
    most_common_direction = train[target].mode().iloc[0]
    baseline_predictions = np.full(len(test), most_common_direction)
    scores = {"Baseline accuracy": accuracy_score(test[target], baseline_predictions)}
    for model_name in model_names:
        model = models[model_name]
        model.fit(train[features], train[target].astype(int))
        predictions = model.predict(test[features])
        model_label = model_name.replace("_", " ").title()
        scores[f"{model_label} accuracy"] = accuracy_score(test[target], predictions)
    return scores
