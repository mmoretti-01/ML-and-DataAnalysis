"""Fetch public Binance spot candles in the project's shared array format."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from data.data_export import INFORMATION


DATA_FILE = Path(__file__).resolve().parent / "crypto_data.npz"
KLINES_URL = "https://data-api.binance.vision/api/v3/klines"


def export_crypto_price_array(
    tickers=("BTCUSDT", "ETHUSDT", "BNBUSDT"),
    days=730,
    interval="1h",
    output=DATA_FILE,
):
    tickers = tuple(tickers)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    histories = {}

    for ticker in tickers:
        rows = []
        next_start_ms = start_ms
        while next_start_ms < end_ms:
            response = requests.get(
                KLINES_URL,
                params={
                    "symbol": ticker,
                    "interval": interval,
                    "startTime": next_start_ms,
                    "endTime": end_ms,
                    "limit": 1000,
                },
                timeout=30,
            )
            response.raise_for_status()
            page = response.json()
            if not page:
                break

            rows.extend(page)
            next_start_ms = int(page[-1][0]) + 1

        history = pd.DataFrame(
            rows,
            columns=[
                "Open time", "Open", "High", "Low", "Close", "Volume",
                "Close time", "Quote volume", "Trades", "Taker buy base",
                "Taker buy quote", "Ignore",
            ],
        )
        history.index = pd.to_datetime(history["Open time"], unit="ms", utc=True)
        histories[ticker] = history.loc[:, list(INFORMATION)].astype(float)

    timestamps = sorted(set().union(*(history.index for history in histories.values())))
    data = np.full((len(tickers), len(INFORMATION), len(timestamps)), np.nan)
    for stock_index, ticker in enumerate(tickers):
        aligned = histories[ticker].reindex(timestamps)
        data[stock_index] = aligned.to_numpy(dtype=float).T

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        data=data,
        tickers=np.asarray(tickers),
        information=np.asarray(INFORMATION),
        timestamps=np.asarray([timestamp.isoformat() for timestamp in timestamps]),
    )
    print(f"Saved crypto array with shape {data.shape} to {output}")
    return data
