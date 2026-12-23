"""Train and evaluate a percentage return regressor."""

from sklearn.metrics import mean_absolute_error
from ml.benchmarks.returns import return_baseline_scores
from ml.models import fit_models


def train_return(train, test, features, target, model_names, tree_max_depth, har_features=()):
    scores = return_baseline_scores(train, test, target)
    predictions_by_model = fit_models(train, test, features, target, model_names, "return", tree_max_depth)
    for model_name, predictions in predictions_by_model.items():
        model_label = model_name.replace("_", " ").title()
        scores[f"{model_label} return MAE (%)"] = mean_absolute_error(test[target], predictions) * 100
    return scores
