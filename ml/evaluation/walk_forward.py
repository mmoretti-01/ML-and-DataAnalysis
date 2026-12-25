"""Evaluate a task through chronological expanding-window folds."""

import pandas as pd

from data.time_utils import interval_to_minutes


def evaluate_walk_forward(dataset, train_task, features, target, horizon, interval, validation, progress_callback=None):
    validation_folds = validation.validation_folds
    horizon_duration = pd.Timedelta(minutes=horizon * interval_to_minutes(interval))
    test_duration = pd.Timedelta(days=validation.test_days)
    final_duration = pd.Timedelta(days=validation.final_test_days)
    final_end = dataset["timestamp"].iloc[-1] + horizon_duration
    final_start = final_end - final_duration
    validation_start = final_start - validation_folds * test_duration
    validation_results = []
    validation_details = []

    for fold in range(validation_folds):
        test_start = validation_start + fold * test_duration
        test_end = test_start + test_duration
        train = dataset[dataset["timestamp"] + horizon_duration <= test_start]
        test = dataset[(dataset["timestamp"] >= test_start) & (dataset["timestamp"] + horizon_duration <= test_end)]
        scores = train_task(train, test, features, target)
        if progress_callback:
            progress_callback((fold + 1) / (validation_folds + 1), f"Completed validation fold {fold + 1} of {validation_folds}")
        validation_results.append(scores)
        validation_details.append({"fold": fold + 1, "test_start": test["timestamp"].min(), "test_end": test["timestamp"].max(), "training_rows": len(train), "test_rows": len(test), "scores": scores})
        print(f"Validation fold {fold + 1}: training rows={len(train)}, test rows={len(test)}")
        for name, score in scores.items():
            print(f"{name}: {score:.4f}")

    print("Average validation scores:")
    average_scores = {}
    for name in validation_results[0]:
        average_scores[name] = sum(scores[name] for scores in validation_results) / len(validation_results)
        print(f"{name}: {average_scores[name]:.4f}")

    train = dataset[dataset["timestamp"] + horizon_duration <= final_start]
    test = dataset[(dataset["timestamp"] >= final_start) & (dataset["timestamp"] + horizon_duration <= final_end)]
    final_result = train_task(train, test, features, target, include_predictions=True)
    if isinstance(final_result, tuple):
        final_scores, final_predictions = final_result
    else:
        final_scores = final_result
        final_predictions = {}
    if progress_callback:
        progress_callback(1.0, "Completed final test")
    print(f"Final test: training rows={len(train)}, test rows={len(test)}")
    for name, score in final_scores.items():
        print(f"{name}: {score:.4f}")
    return {
        "validation_folds": validation_details,
        "validation_average": average_scores,
        "final_test": {
            "test_start": test["timestamp"].min(),
            "test_end": test["timestamp"].max(),
            "requested_days": validation.final_test_days,
            "training_rows": len(train),
            "test_rows": len(test),
            "scores": final_scores,
            "predictions": final_predictions,
            "actual_values": test[target].to_numpy().tolist(),
            "spot_prices": test["spot_price"].tolist() if "spot_price" in test else [],
            "timestamps": test["timestamp"].tolist(),
        },
    }
