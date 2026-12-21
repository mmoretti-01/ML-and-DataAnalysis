"""Prepare the time split and start the selected prediction task."""

from ml.prepare_data import CORRELATION_WINDOW, DATA_FILE, HORIZON, INTERVAL, RELATED_TICKERS, TARGET_TICKER, VOLATILITY_WINDOW, prepare_dataset
from ml.train_direction import train_direction
from ml.train_return import train_return
from ml.train_volatility import train_volatility
from ml.walk_forward import evaluate_walk_forward


def train_models(target_ticker=TARGET_TICKER, related_tickers=RELATED_TICKERS, volatility_window=VOLATILITY_WINDOW, correlation_window=CORRELATION_WINDOW, horizon=HORIZON, interval=INTERVAL, task="direction", model_names=("decision_tree",), tree_max_depth=3, har_windows_days=(1, 7, 30), features=None, data_file=DATA_FILE, test_days=1, validation_folds=1, final_test_days=1, progress_callback=None):
    if progress_callback:
        progress_callback(0.0, "Preparing the ML dataset")
    if features is None:
        features = ["simple_return", "rolling_volatility", *[f"correlation_{ticker.lower()}" for ticker in related_tickers], "past_signed_semivolatility"]
    features = list(features)
    target = {"direction": "future_direction", "return": "future_return", "volatility": "future_volatility"}[task]
    har_features = [f"har_rv_{days}d" for days in har_windows_days] if task == "volatility" and har_windows_days else []
    dataset = prepare_dataset(target_ticker, related_tickers, volatility_window, correlation_window, horizon, interval, task, data_file, har_windows_days=har_windows_days if har_features else ())
    print(f"Target ticker: {target_ticker}")
    print(f"Target feature: {target}")
    print(f"Training features: {', '.join(features)}")
    if har_features:
        print(f"HAR-RV windows: {', '.join(har_features)}")
    print(f"Interval: {interval}; prediction horizon: {horizon} bar(s)")
    print(f"Feature windows: volatility={volatility_window}, correlation={correlation_window} returns")
    if progress_callback:
        progress_callback(0.1, "Prepared dataset; starting model evaluation")
    train_task = {"direction": train_direction, "return": train_return, "volatility": train_volatility}[task]
    def report_evaluation_progress(fraction, message):
        if progress_callback:
            progress_callback(0.1 + 0.9 * fraction, message)

    results = evaluate_walk_forward(dataset, lambda train, test, selected_features, selected_target: train_task(train, test, selected_features, selected_target, model_names, tree_max_depth, har_features), features, target, horizon, interval, test_days, validation_folds, final_test_days, progress_callback=report_evaluation_progress)
    results["final_test"]["requested_days"] = final_test_days
    results.update({"target_ticker": target_ticker, "task": task, "horizon": horizon, "interval": interval, "features": features, "model_names": model_names, "tree_max_depth": tree_max_depth, "har_windows_days": har_windows_days if har_features else ()})
    return results


if __name__ == "__main__":
    train_models()
