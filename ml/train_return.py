"""Train and evaluate a percentage return regressor."""

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from ml.benchmarks.returns import return_baseline_scores


def train_return(train, test, features, target, model_names, tree_max_depth, har_features=()):
    models = {"linear_regression": make_pipeline(StandardScaler(), LinearRegression()), "decision_tree": DecisionTreeRegressor(max_depth=tree_max_depth, random_state=0)}
    scores = return_baseline_scores(train, test, target)
    for model_name in model_names:
        model = models[model_name]
        model.fit(train[features], train[target])
        predictions = model.predict(test[features])
        model_label = model_name.replace("_", " ").title()
        scores[f"{model_label} return MAE (%)"] = mean_absolute_error(test[target], predictions) * 100
    return scores
