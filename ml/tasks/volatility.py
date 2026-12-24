"""Train realized-variance models and score them as volatility forecasts."""

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.models import fit_models


def ewma_variance_forecast(test, horizon):
    return test["ewma_variance"].to_numpy() * horizon


def garch_variance_forecast(train, test, context, horizon):
    returns = np.log1p(train["simple_return"].to_numpy()) * 100
    sample_variance = np.var(returns)

    def filter_variance(values, omega, alpha, beta, initial_variance):
        inputs = np.r_[initial_variance, omega + alpha * values[:-1] ** 2]
        return lfilter([1], [1, -beta], inputs)

    def negative_log_likelihood(parameters):
        omega, alpha, beta = parameters
        conditional_variance = filter_variance(returns, omega, alpha, beta, sample_variance)
        conditional_variance = np.maximum(conditional_variance, 1e-12)
        return 0.5 * np.mean(np.log(conditional_variance) + returns**2 / conditional_variance)

    fit = minimize(negative_log_likelihood, (sample_variance * 0.05, 0.05, 0.90), method="SLSQP", bounds=((1e-12, max(sample_variance, 1e-8)), (1e-6, 0.999), (1e-6, 0.999)), constraints=({"type": "ineq", "fun": lambda parameters: 0.999 - parameters[1] - parameters[2]},))
    omega, alpha, beta = fit.x
    conditional_variance = filter_variance(returns, omega, alpha, beta, sample_variance)
    next_variance = omega + alpha * returns[-1] ** 2 + beta * conditional_variance[-1]
    long_run_variance = omega / (1 - alpha - beta)
    rho = alpha + beta
    test_times = set(test["timestamp"])
    predictions = {}
    for row in context.itertuples(index=False):
        row_return = np.log1p(row.simple_return) * 100
        next_variance = omega + alpha * row_return**2 + beta * next_variance
        if row.timestamp in test_times:
            total_variance = horizon * long_run_variance + (next_variance - long_run_variance) * (1 - rho**horizon) / (1 - rho)
            predictions[row.timestamp] = max(total_variance, 1e-12) / 10000
    return np.array([predictions[timestamp] for timestamp in test["timestamp"]])


def har_variance_forecast(train, test, target, features):
    training = np.log(np.maximum(train[features].to_numpy(), 1e-16))
    outcomes = np.log(np.maximum(train[target].to_numpy() ** 2, 1e-16))
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(training, outcomes)
    predictions = np.exp(model.predict(np.log(np.maximum(test[features].to_numpy(), 1e-16))))
    return np.maximum(predictions, 1e-16)


def score_variance_forecast(actual_variance, predicted_variance):
    predicted_variance = np.maximum(predicted_variance, 1e-16)
    actual_volatility = np.sqrt(actual_variance)
    predicted_volatility = np.sqrt(predicted_variance)
    mae = mean_absolute_error(actual_volatility, predicted_volatility)
    qlike = np.mean(np.log(predicted_variance) + actual_variance / predicted_variance)
    return mae, qlike, predicted_volatility


def train_volatility(train, test, features, target, model_names, tree_max_depth, har_features, horizon, context, include_predictions=False):
    actual_variance = test[target].to_numpy() ** 2
    forecasts = {
        "Persistence": np.maximum(test["past_realized_volatility"].to_numpy() ** 2, 1e-16),
        "EWMA": np.maximum(ewma_variance_forecast(test, horizon), 1e-16),
        "GARCH": garch_variance_forecast(train, test, context, horizon),
    }
    if har_features:
        forecasts["HAR-RV"] = har_variance_forecast(train, test, target, har_features)
    transformed_train = train.copy()
    transformed_train[target] = np.log(np.maximum(train[target].to_numpy() ** 2, 1e-16))
    model_predictions = fit_models(transformed_train, test, features, target, model_names, "volatility", tree_max_depth)
    for model_name, predictions in model_predictions.items():
        forecasts[model_name.replace("_", " ").title()] = np.maximum(np.exp(predictions), 1e-16)

    scores = {}
    predictions_by_model = {}
    for model_name, predicted_variance in forecasts.items():
        mae, qlike, predicted_volatility = score_variance_forecast(actual_variance, predicted_variance)
        scores[f"{model_name} · MAE"] = mae
        scores[f"{model_name} · QLIKE"] = qlike
        if model_name in {name.replace("_", " ").title() for name in model_names}:
            predictions_by_model[model_name.lower().replace(" ", "_")] = predicted_volatility.tolist()
    if include_predictions:
        return scores, predictions_by_model
    return scores
