"""Train a direction classifier or volatility regressor."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ml.prepare_data import (
    CORRELATION_WINDOW,
    DATA_FILE,
    HORIZON,
    INTERVAL,
    RELATED_TICKERS,
    TARGET_TICKER,
    VOLATILITY_WINDOW,
    prepare_dataset,
)


def train_models(
    target_ticker=TARGET_TICKER,
    related_tickers=RELATED_TICKERS,
    volatility_window=VOLATILITY_WINDOW,
    correlation_window=CORRELATION_WINDOW,
    horizon=HORIZON,
    interval=INTERVAL,
    task="direction",
    features=None,
    data_file=DATA_FILE,
):
    if features is None:
        features = ["simple_return", "rolling_volatility"] + [
            f"correlation_{ticker.lower()}" for ticker in related_tickers
        ]
        features.append("past_signed_semivolatility")
    features = list(features)

    target = "future_direction" if task == "direction" else "future_volatility"

    dataset = prepare_dataset(
        target_ticker,
        related_tickers,
        volatility_window,
        correlation_window,
        horizon,
        interval,
        task,
        data_file,
    )
    split_at = int(len(dataset) * 0.85)
    train = dataset.iloc[: split_at - horizon]
    test = dataset.iloc[split_at:]

    print(f"Target ticker: {target_ticker}")
    print(f"Target feature: {target}")
    print(f"Training features: {', '.join(features)}")
    print(f"Interval: {interval}; prediction horizon: {horizon} bar(s)")
    print(
        f"Feature windows: volatility={volatility_window}, "
        f"correlation={correlation_window} returns"
    )
    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")

    if task == "volatility":
        tree = DecisionTreeRegressor(max_depth=3, random_state=0)
        tree.fit(train[features], train[target])
        predictions = tree.predict(test[features])
        baseline_predictions = test["past_realized_volatility"]
        print(
            "Persistence baseline MAE: "
            f"{mean_absolute_error(test[target], baseline_predictions):.6f}"
        )
        print(f"Decision tree MAE: {mean_absolute_error(test[target], predictions):.6f}")
    else:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[features], train[target].astype(int))
        predictions = model.predict(test[features])

        tree = DecisionTreeClassifier(max_depth=5, random_state=0)
        tree.fit(train[features], train[target].astype(int))
        tree_predictions = tree.predict(test[features])

        most_common_direction = train[target].mode().iloc[0]
        baseline_predictions = np.full(len(test), most_common_direction)
        print(f"Most common training direction: {most_common_direction:.0f}")
        print(f"Baseline accuracy: {accuracy_score(test[target], baseline_predictions):.3f}")
        print(f"Logistic regression accuracy: {accuracy_score(test[target], predictions):.3f}")
        print(f"Decision tree accuracy: {accuracy_score(test[target], tree_predictions):.3f}")


if __name__ == "__main__":
    train_models()
