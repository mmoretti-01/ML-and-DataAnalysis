"""Run the same volatility models over several forecast horizons."""

from ml.train_models import train_models


def compare_volatility_horizons(horizons, progress_callback=None, **settings):
    results = {}
    for position, (label, horizon) in enumerate(horizons.items()):
        def report_progress(fraction, message):
            if progress_callback:
                progress_callback((position + fraction) / len(horizons), f"{label}: {message}")

        results[label] = train_models(horizon=horizon, task="volatility", har_windows_days=(1, 7, 30), progress_callback=report_progress, **settings)
    return results
