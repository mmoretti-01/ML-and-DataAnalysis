"""Train and evaluate the direction classifiers."""

from sklearn.metrics import accuracy_score
from ml.benchmarks.direction import majority_direction_accuracy
from ml.models import fit_models


def train_direction(train, test, features, target, model_names, tree_max_depth, har_features=()):
    scores = {"Majority direction baseline accuracy": majority_direction_accuracy(train, test, target)}
    predictions_by_model = fit_models(train, test, features, target, model_names, "direction", tree_max_depth)
    for model_name, predictions in predictions_by_model.items():
        model_label = model_name.replace("_", " ").title()
        scores[f"{model_label} accuracy"] = accuracy_score(test[target], predictions)
    return scores
