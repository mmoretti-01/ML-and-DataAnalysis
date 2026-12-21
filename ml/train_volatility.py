"""Train and evaluate a future volatility regressor."""

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from ml.benchmarks.volatility import har_rv_mae, persistence_volatility_mae


def train_volatility(train, test, features, target, model_names, tree_max_depth, har_features):
    models = {"linear_regression": make_pipeline(StandardScaler(), LinearRegression()), "decision_tree": DecisionTreeRegressor(max_depth=tree_max_depth, random_state=0)}
    scores = {"Persistence volatility baseline MAE": persistence_volatility_mae(test, target)}
    if har_features:
        scores["HAR-RV benchmark MAE"] = har_rv_mae(train, test, target, har_features)
    for model_name in model_names:
        model = models[model_name]
        model.fit(train[features], train[target])
        predictions = model.predict(test[features])
        model_label = model_name.replace("_", " ").title()
        scores[f"{model_label} MAE"] = mean_absolute_error(test[target], predictions)
    return scores
