"""Merge price archives that use the shared OHLCV array layout."""

from pathlib import Path

import numpy as np


def merge_price_files(files, output):
    sources = []
    for file in files:
        with np.load(file, allow_pickle=False) as saved:
            sources.append({key: saved[key].copy() for key in saved.files})

    information = sources[0]["information"]
    tickers = np.concatenate([source["tickers"] for source in sources])
    timestamps = sorted(
        set().union(*(source["timestamps"].astype(str) for source in sources))
    )
    time_positions = {timestamp: index for index, timestamp in enumerate(timestamps)}
    data = np.full((len(tickers), len(information), len(timestamps)), np.nan)

    ticker_start = 0
    for source in sources:
        ticker_end = ticker_start + len(source["tickers"])
        for source_time, timestamp in enumerate(source["timestamps"].astype(str)):
            data[ticker_start:ticker_end, :, time_positions[timestamp]] = source[
                "data"
            ][:, :, source_time]
        ticker_start = ticker_end

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        data=data,
        tickers=tickers,
        information=information,
        timestamps=np.asarray(timestamps),
    )
    print(f"Merged {len(tickers)} assets into {output}")
