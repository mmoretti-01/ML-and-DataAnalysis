"""Run the same volatility models over several forecast horizons."""

from dataclasses import replace

from ml.train_models import train_models


def compare_volatility_horizons(horizons, market, forecast, validation, models, progress_callback=None):
    results = {}
    for position, (label, horizon) in enumerate(horizons.items()):
        def report_progress(fraction, message):
            if progress_callback:
                progress_callback((position + fraction) / len(horizons), f"{label}: {message}")

        current = replace(forecast, horizon=horizon)
        results[label] = train_models(market, current, validation, models, progress_callback=report_progress)
    return results
