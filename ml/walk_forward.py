"""Evaluate a task through chronological expanding-window folds."""

import pandas as pd


def evaluate_walk_forward(dataset, train_task, features, target, horizon, interval, test_days, validation_folds, final_test_days, progress_callback=None):
    minutes_per_unit = {"m": 1, "h": 60, "d": 1440}
    horizon_duration = pd.Timedelta(minutes=horizon * int(interval[:-1]) * minutes_per_unit[interval[-1]])
    test_duration = pd.Timedelta(days=test_days)
    final_duration = pd.Timedelta(days=final_test_days)
    final_end = dataset["timestamp"].iloc[-1] + horizon_duration
    final_start = final_end - final_duration
    validation_start = final_start - validation_folds * test_duration
    validation_results = []

    for fold in range(validation_folds):
        test_start = validation_start + fold * test_duration
        test_end = test_start + test_duration
        train = dataset[dataset["timestamp"] + horizon_duration <= test_start]
        test = dataset[(dataset["timestamp"] >= test_start) & (dataset["timestamp"] + horizon_duration <= test_end)]
        scores = train_task(train, test, features, target)
        if progress_callback:
            progress_callback((fold + 1) / (validation_folds + 1), f"Completed validation fold {fold + 1} of {validation_folds}")
        validation_results.append(scores)
        print(f"Validation fold {fold + 1}: training rows={len(train)}, test rows={len(test)}")
        for name, score in scores.items():
            print(f"{name}: {score:.4f}")

    print("Average validation scores:")
    for name in validation_results[0]:
        print(f"{name}: {sum(scores[name] for scores in validation_results) / len(validation_results):.4f}")

    train = dataset[dataset["timestamp"] + horizon_duration <= final_start]
    test = dataset[(dataset["timestamp"] >= final_start) & (dataset["timestamp"] + horizon_duration <= final_end)]
    final_scores = train_task(train, test, features, target)
    if progress_callback:
        progress_callback(1.0, "Completed final test")
    print(f"Final test: training rows={len(train)}, test rows={len(test)}")
    for name, score in final_scores.items():
        print(f"{name}: {score:.4f}")
