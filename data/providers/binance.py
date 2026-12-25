"""Fetch public Binance spot candles in the project's shared array format."""

from datetime import datetime, timedelta, timezone
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from data.time_utils import days_to_bars, interval_to_minutes
from data.providers.yahoo import INFORMATION as OHLCV
from data.archive.merge import merge_archive_data


DATA_FILE = Path(__file__).resolve().parents[1] / "local" / "crypto_data.npz"
KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
INFORMATION = (*OHLCV, "Quote volume", "Trades", "Taker buy base", "Taker buy quote")


def export_crypto_price_array(tickers=("BTCUSDT", "ETHUSDT", "BNBUSDT"), days=730, interval="1h", output=DATA_FILE, progress_callback=None):
    tickers = tuple(tickers)
    interval_minutes = interval_to_minutes(interval)
    interval_seconds = interval_minutes * 60
    end_seconds = int(datetime.now(timezone.utc).timestamp() // interval_seconds) * interval_seconds
    end = datetime.fromtimestamp(end_seconds, timezone.utc)
    start = end - timedelta(days=days)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000) - 1
    histories = {}
    pages_per_ticker = max(1, ceil(days_to_bars(days, interval_minutes) / 1000))
    for ticker_index, ticker in enumerate(tickers):
        rows = []
        next_start_ms = start_ms
        ticker_pages = 0
        while next_start_ms < end_ms:
            response = requests.get(KLINES_URL, params={"symbol": ticker, "interval": interval, "startTime": next_start_ms, "endTime": end_ms, "limit": 1000,}, timeout=30,)
            response.raise_for_status()
            page = response.json()
            if not page:
                break

            rows.extend(page)
            ticker_pages += 1
            if progress_callback:
                fraction = (ticker_index + min(ticker_pages / pages_per_ticker, 1.0)) / len(tickers)
                progress_callback(fraction, f"Fetched {ticker} data page {ticker_pages} of about {pages_per_ticker}")
            next_start_ms = int(page[-1][6]) + 1  # First millisecond after the last close.

        history = pd.DataFrame(
            rows,
            columns=["Open time", "Open", "High", "Low", "Close", "Volume", "Close time", "Quote volume", "Trades", "Taker buy base", "Taker buy quote", "Ignore",],
        )
        history.index = pd.to_datetime(history["Close time"], unit="ms", utc=True) + pd.Timedelta(milliseconds=1)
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
    np.savez_compressed(output, data=data, tickers=np.asarray(tickers), information=np.asarray(INFORMATION), timestamps=np.asarray([timestamp.isoformat() for timestamp in timestamps]), interval=np.asarray(interval))
    print(f"Saved crypto array with shape {data.shape} to {output}")
    return data


def update_crypto_price_array(tickers=("BTCUSDT", "ETHUSDT", "BNBUSDT"), days=730, interval="1h", output=DATA_FILE, progress_callback=None):
    tickers = tuple(tickers)
    output = Path(output)
    if not output.exists():
        return export_crypto_price_array(tickers, days, interval, output, progress_callback)

    with np.load(output, allow_pickle=False) as saved:
        old_data = saved["data"]
        old_tickers = saved["tickers"].astype(str).tolist()
        old_information = saved["information"].astype(str).tolist()
        old_timestamps = saved["timestamps"].astype(str).tolist()
        old_interval = str(saved["interval"].item()) if "interval" in saved.files else ""

    if old_tickers != list(tickers) or old_interval != interval or old_information != list(INFORMATION):
        print("Crypto archive settings changed; downloading the configured history again.")
        return export_crypto_price_array(tickers, days, interval, output, progress_callback)

    interval_minutes = interval_to_minutes(interval)
    end_seconds = int(datetime.now(timezone.utc).timestamp() // (interval_minutes * 60)) * interval_minutes * 60
    end = datetime.fromtimestamp(end_seconds, timezone.utc)
    retention_start = end - timedelta(days=days)
    oldest_timestamp = pd.to_datetime(old_timestamps[0], utc=True).to_pydatetime()
    last_timestamp = pd.to_datetime(old_timestamps[-1], utc=True).to_pydatetime()
    missing_days = max(
        ceil((end - last_timestamp).total_seconds() / 86400) + 1,
        ceil((oldest_timestamp - retention_start).total_seconds() / 86400) + 1,
    )
    update_days = min(days, max(2, missing_days))
    temporary_output = output.with_name(f".{output.stem}_update.npz")
    new_data = export_crypto_price_array(tickers, update_days, interval, temporary_output, progress_callback)

    with np.load(temporary_output, allow_pickle=False) as saved:
        new_timestamps = saved["timestamps"].astype(str).tolist()
    temporary_output.unlink()

    merge_archive_data(old_data, old_timestamps, new_data, new_timestamps, tickers, old_information, interval, days, end, output, close_times=True)
    with np.load(output, allow_pickle=False) as saved:
        data = saved["data"]
    print(f"Updated crypto archive with shape {data.shape} at {output}")
    return data
