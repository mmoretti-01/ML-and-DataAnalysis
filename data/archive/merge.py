"""Helpers for merging new candles into a local market-data archive."""

from datetime import timedelta
from pathlib import Path

import numpy as np


def merge_archive_data(old_data, old_timestamps, new_data, new_timestamps, tickers, information, interval, days, end, output, close_times=False):
    timestamps = sorted(set(old_timestamps) | set(new_timestamps))
    time_positions = {timestamp: position for position, timestamp in enumerate(timestamps)}
    data = np.full((len(tickers), len(information), len(timestamps)), np.nan)
    for source_data, source_timestamps in ((old_data, old_timestamps), (new_data, new_timestamps)):
        for source_position, timestamp in enumerate(source_timestamps):
            data[:, :, time_positions[timestamp]] = source_data[:, :, source_position]

    cutoff = (end - timedelta(days=days)).isoformat()
    keep = [position for position, timestamp in enumerate(timestamps) if timestamp > cutoff or (timestamp == cutoff and not close_times)]
    timestamps = [timestamps[position] for position in keep]
    data = data[:, :, keep]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, data=data, tickers=np.asarray(tickers), information=np.asarray(information), timestamps=np.asarray(timestamps), interval=np.asarray(interval))
    return data
