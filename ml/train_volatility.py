"""Train and evaluate a future volatility regressor."""

from sklearn.metrics import mean_absolute_error
from ml.benchmarks.volatility import har_rv_mae, persistence_volatility_mae
from ml.models import fit_models


def train_volatility(train, test, features, target, model_names, tree_max_depth, har_features, include_predictions=False):
    scores = {"Persistence volatility baseline MAE": persistence_volatility_mae(test, target)}
    if har_features:
        scores["HAR-RV benchmark MAE"] = har_rv_mae(train, test, target, har_features)
    predictions_by_model = fit_models(train, test, features, target, model_names, "volatility", tree_max_depth)
    for model_name, predictions in predictions_by_model.items():
        model_label = model_name.replace("_", " ").title()
        scores[f"{model_label} MAE"] = mean_absolute_error(test[target], predictions)
    predictions_by_model = {name: values.tolist() for name, values in predictions_by_model.items()}
    if include_predictions:
        return scores, predictions_by_model
    return scores
