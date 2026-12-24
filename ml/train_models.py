"""Prepare the time split and start the selected prediction task."""

import pandas as pd

from ml.prepare_data import CORRELATION_WINDOW, DATA_FILE, HORIZON, INTERVAL, RELATED_TICKERS, TARGET_TICKER, VOLATILITY_WINDOW, prepare_dataset
from ml.tasks.direction import train_direction
from ml.tasks.kou import KOU_FEATURES, KOU_TARGETS, predict_kou_parameters, train_kou_parameters
from ml.tasks.returns import train_return
from ml.tasks.volatility import train_volatility
from ml.evaluation.walk_forward import evaluate_walk_forward


def train_models(target_ticker=TARGET_TICKER, related_tickers=RELATED_TICKERS, volatility_window=VOLATILITY_WINDOW, correlation_window=CORRELATION_WINDOW, horizon=HORIZON, interval=INTERVAL, task="direction", model_names=("decision_tree",), tree_max_depth=3, har_windows_days=(1, 7, 30), features=None, data_file=DATA_FILE, test_days=1, validation_folds=1, final_test_days=1, kou_estimation_window=None, kou_estimate_step=None, progress_callback=None, kou_sample_bars=1):
    if progress_callback:
        progress_callback(0.0, "Preparing the ML dataset")
    if task == "kou_parameters":
        features = list(KOU_FEATURES)
    elif features is None:
        features = ["simple_return", "rolling_volatility", *[f"correlation_{ticker.lower()}" for ticker in related_tickers], "past_signed_semivolatility"]
    features = list(features)
    interval_minutes = int(interval[:-1]) * {"m": 1, "h": 60, "d": 1440}[interval[-1]]
    bars_per_day = 1440 // interval_minutes
    kou_estimation_window = kou_estimation_window or 30 * bars_per_day
    kou_estimate_step = kou_estimate_step or bars_per_day
    target = {"direction": "future_direction", "return": "future_return", "volatility": "future_volatility", "kou_parameters": list(KOU_TARGETS)}[task]
    har_features = [f"har_rv_{days}d" for days in har_windows_days] if task == "volatility" and har_windows_days else []
    dataset = prepare_dataset(target_ticker, related_tickers, volatility_window, correlation_window, horizon, interval, task, data_file, har_windows_days=har_windows_days if har_features else (), kou_estimation_window=kou_estimation_window, kou_estimate_step=kou_estimate_step, include_latest_kou=task == "kou_parameters", kou_sample_bars=kou_sample_bars)
    if task == "kou_parameters":
        latest = dataset.tail(1)[["timestamp", "spot_price", *features]]
        print(f"Kou boundary hits over {dataset.attrs['window_count']} windows: {dataset.attrs['boundary_counts']}")
        dataset = dataset.iloc[:-1]
    print(f"Target ticker: {target_ticker}")
    print(f"Target feature: {', '.join(target) if isinstance(target, list) else target}")
    print(f"Training features: {', '.join(features)}")
    if har_features:
        print(f"HAR-RV windows: {', '.join(har_features)}")
    print(f"Interval: {interval}; prediction horizon: {horizon} bar(s)")
    print(f"Feature windows: volatility={volatility_window}, correlation={correlation_window} returns")
    if task == "kou_parameters":
        print(f"Kou estimation window: {kou_estimation_window} bars; new estimates every {kou_estimate_step} bars")
    if progress_callback:
        progress_callback(0.1, "Prepared dataset; starting model evaluation")
    def train_task(train, test, selected_features, selected_target, include_predictions=False):
        if task == "kou_parameters":
            return train_kou_parameters(train, test, selected_features, model_names, tree_max_depth, include_predictions=include_predictions)
        if task == "volatility":
            context = dataset[(dataset["timestamp"] > train["timestamp"].max()) & (dataset["timestamp"] <= test["timestamp"].max())]
            return train_volatility(train, test, selected_features, selected_target, model_names, tree_max_depth, har_features, horizon, context, include_predictions=include_predictions)
        selected_task = train_direction if task == "direction" else train_return
        return selected_task(train, test, selected_features, selected_target, model_names, tree_max_depth, har_features)

    def report_evaluation_progress(fraction, message):
        if progress_callback:
            progress_callback(0.1 + 0.9 * fraction, message)

    results = evaluate_walk_forward(dataset, train_task, features, target, horizon, interval, test_days, validation_folds, final_test_days, progress_callback=report_evaluation_progress)
    results["final_test"]["requested_days"] = final_test_days
    interval_minutes = int(interval[:-1]) * {"m": 1, "h": 60, "d": 1440}[interval[-1]]
    results["final_test"]["horizon_days"] = horizon * interval_minutes / 1440
    if task == "volatility":
        final_test = results["final_test"]
        last_index = -1
        final_test["last_forecast"] = {
            "timestamp": final_test["timestamps"][last_index],
            "target_end": final_test["timestamps"][last_index] + pd.Timedelta(minutes=horizon * interval_minutes),
            "horizon_days": final_test["horizon_days"],
            "spot_price": final_test["spot_prices"][last_index],
            "actual_volatility": final_test["actual_values"][last_index],
            "predictions": {model_name: values[last_index] for model_name, values in final_test["predictions"].items()},
        }
    if task == "kou_parameters":
        final_test = results["final_test"]
        final_test["last_forecast"] = {
            "timestamp": final_test["timestamps"][-1],
            "target_end": final_test["timestamps"][-1] + pd.Timedelta(minutes=horizon * interval_minutes),
            "spot_price": final_test["spot_prices"][-1],
            "actual_parameters": dict(zip(KOU_TARGETS, final_test["actual_values"][-1])),
            "predicted_parameters": {model_name: dict(zip(KOU_TARGETS, values[-1])) for model_name, values in final_test["predictions"].items()},
        }
        # After scoring the holdout, refit on every completed horizon for the latest price.
        predictions = predict_kou_parameters(dataset, latest, features, model_names, tree_max_depth)
        results["latest_forecast"] = {
            "timestamp": latest["timestamp"].iloc[0],
            "target_end": latest["timestamp"].iloc[0] + pd.Timedelta(minutes=horizon * interval_minutes),
            "spot_price": latest["spot_price"].iloc[0],
            "predicted_parameters": {name: values.iloc[0].to_dict() for name, values in predictions.items()},
        }
        results["latest_forecast"]["predicted_parameters"]["persistence"] = dict(zip(KOU_TARGETS, latest[list(KOU_FEATURES)].iloc[0]))
        results["kou_boundary_counts"] = dataset.attrs["boundary_counts"]
        results["kou_window_count"] = dataset.attrs["window_count"]
    results.update({"target_ticker": target_ticker, "task": task, "horizon": horizon, "interval": interval, "features": features, "model_names": model_names, "tree_max_depth": tree_max_depth, "har_windows_days": har_windows_days if har_features else (), "kou_estimation_window": kou_estimation_window if task == "kou_parameters" else None, "kou_estimate_step": kou_estimate_step if task == "kou_parameters" else None})
    return results


if __name__ == "__main__":
    train_models()
