"""Forecast future Kou parameter estimates with shared ML regressors."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from ml.models import fit_models


KOU_TARGETS = (
    "future_annual_diffusion_volatility",
    "future_annual_jump_intensity",
    "future_upward_jump_probability",
    "future_upward_jump_rate",
    "future_downward_jump_rate",
)
KOU_FEATURES = tuple(target.replace("future_", "kou_") for target in KOU_TARGETS)


def transform_kou_parameters(parameters):
    transformed = parameters.copy()
    transformed["future_annual_diffusion_volatility"] = np.log(parameters["future_annual_diffusion_volatility"])
    transformed["future_annual_jump_intensity"] = np.log(parameters["future_annual_jump_intensity"])
    transformed["future_upward_jump_probability"] = np.log(parameters["future_upward_jump_probability"] / (1 - parameters["future_upward_jump_probability"]))
    transformed["future_upward_jump_rate"] = np.log(parameters["future_upward_jump_rate"] - 1)
    transformed["future_downward_jump_rate"] = np.log(parameters["future_downward_jump_rate"])
    return transformed


def inverse_transform_kou_parameters(parameters):
    predicted = pd.DataFrame(parameters, columns=KOU_TARGETS)
    predicted["future_annual_diffusion_volatility"] = np.exp(predicted["future_annual_diffusion_volatility"])
    predicted["future_annual_jump_intensity"] = np.exp(predicted["future_annual_jump_intensity"])
    predicted["future_upward_jump_probability"] = 1 / (1 + np.exp(-predicted["future_upward_jump_probability"]))
    predicted["future_upward_jump_rate"] = 1 + np.exp(predicted["future_upward_jump_rate"])
    predicted["future_downward_jump_rate"] = np.exp(predicted["future_downward_jump_rate"])
    return predicted


def predict_kou_parameters(train, test, features, model_names, tree_max_depth):
    transformed_train = train.copy()
    transformed_train[list(KOU_TARGETS)] = transform_kou_parameters(train[list(KOU_TARGETS)])
    predictions = fit_models(transformed_train, test, features, list(KOU_TARGETS), model_names, "kou_parameters", tree_max_depth)
    return {name: inverse_transform_kou_parameters(values) for name, values in predictions.items()}


def train_kou_parameters(train, test, features, model_names, tree_max_depth, include_predictions=False):
    test_targets = test[list(KOU_TARGETS)]
    predictions = predict_kou_parameters(train, test, features, model_names, tree_max_depth)
    baseline_values = test[list(KOU_FEATURES)].to_numpy()
    baseline_name = "Persistence baseline"
    scores = {}
    for column, target in enumerate(KOU_TARGETS):
        parameter_name = target.removeprefix("future_")
        scores[f"{baseline_name} · {parameter_name} MAE"] = mean_absolute_error(test_targets.iloc[:, column], baseline_values[:, column])
    predictions_by_model = {}
    for model_name, parameter_values in predictions.items():
        predictions_by_model[model_name] = parameter_values.to_numpy().tolist()
        for column, target in enumerate(KOU_TARGETS):
            parameter_name = target.removeprefix("future_")
            scores[f"{model_name.replace('_', ' ').title()} · {parameter_name} MAE"] = mean_absolute_error(test_targets.iloc[:, column], parameter_values.iloc[:, column])
    if include_predictions:
        predictions_by_model["persistence"] = baseline_values.tolist()
        return scores, predictions_by_model
    return scores
