"""Shared model fitting for the ML tasks."""

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def make_model(model_name, task, tree_max_depth):
    if model_name == "linear_regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if model_name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if task == "direction":
        return DecisionTreeClassifier(max_depth=tree_max_depth, random_state=0)
    return DecisionTreeRegressor(max_depth=tree_max_depth, random_state=0)


def fit_models(train, test, features, targets, model_names, task, tree_max_depth):
    target_values = train[targets].astype(int) if task == "direction" else train[targets]
    predictions = {}
    for model_name in model_names:
        model = make_model(model_name, task, tree_max_depth)
        model.fit(train[features], target_values)
        predictions[model_name] = model.predict(test[features])
    return predictions
