"""Fetch public Binance spot candles in the project's shared array format."""

from datetime import datetime, timedelta, timezone
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from data.data_export import INFORMATION


DATA_FILE = Path(__file__).resolve().parent / "crypto_data.npz"
KLINES_URL = "https://data-api.binance.vision/api/v3/klines"


def export_crypto_price_array(tickers=("BTCUSDT", "ETHUSDT", "BNBUSDT"), days=730, interval="1h", output=DATA_FILE, progress_callback=None):
    tickers = tuple(tickers)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    histories = {}
    interval_minutes = int(interval[:-1]) * {"m": 1, "h": 60, "d": 1440}[interval[-1]]
    pages_per_ticker = max(1, ceil(days * 1440 / interval_minutes / 1000))
    for ticker_index, ticker in enumerate(tickers):
        rows = []
        next_start_ms = start_ms
        ticker_pages = 0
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
            ticker_pages += 1
            if progress_callback:
                fraction = (ticker_index + min(ticker_pages / pages_per_ticker, 1.0)) / len(tickers)
                progress_callback(fraction, f"Fetched {ticker} data page {ticker_pages} of about {pages_per_ticker}")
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
        if progress_callback:
            message = f"Fetched {ticker} data" if rows else f"No data returned for {ticker}"
            progress_callback((ticker_index + 1) / len(tickers), message)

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
