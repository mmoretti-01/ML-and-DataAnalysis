from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

INFORMATION = ("Open", "High", "Low", "Close", "Volume")
DATA_FILE = Path(__file__).resolve().parent / "stock_data.npz"


def fetch_prices(ticker="AAPL", period="5d", interval="1h", start=None, end=None):
    ticker_data = yf.Ticker(ticker)
    if start is None and end is None:
        return ticker_data.history(period=period, interval=interval)
    return ticker_data.history(start=start, end=end, interval=interval)


def export_price_array(tickers=("AAPL",), period="5d", interval="1h", days=None, output=DATA_FILE, progress_callback=None):
    """Fetch OHLCV history and save it as a labeled 3D NumPy array."""
    if isinstance(tickers, str):
        tickers = (tickers,)
    tickers = tuple(tickers)

    histories = {}
    completed = 0
    if days is not None:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        chunk_days = 7 if interval == "1m" else days
        chunks_per_ticker = (days + chunk_days - 1) // chunk_days
        total_steps = len(tickers) * chunks_per_ticker
    else:
        total_steps = len(tickers)

    for ticker in tickers:
        if days is None:
            history = fetch_prices(ticker, period=period, interval=interval)
        else:
            chunks = []
            chunk_start = start
            ticker_chunk = 0
            while chunk_start < end:
                chunk_end = min(chunk_start + timedelta(days=chunk_days), end)
                chunks.append(
                    fetch_prices(ticker, interval=interval, start=chunk_start, end=chunk_end)
                )
                completed += 1
                ticker_chunk += 1
                if progress_callback:
                    progress_callback(completed / total_steps, f"Fetched {ticker} data chunk {ticker_chunk} of {chunks_per_ticker}")
                chunk_start = chunk_end
            history = pd.concat(chunks)
            history = history[~history.index.duplicated(keep="last")]

        # Normalize timestamps so histories from different exchanges can align.
        if history.index.tz is None:
            history.index = history.index.tz_localize("UTC")
        else:
            history.index = history.index.tz_convert("UTC")
        histories[ticker] = history
        if days is None:
            completed += 1
            if progress_callback:
                progress_callback(completed / total_steps, f"Fetched {ticker} data")

    timestamps = sorted(set().union(*(history.index for history in histories.values())))
    timestamp_index = np.asarray([timestamp.isoformat() for timestamp in timestamps])

    # Array layout: data[stock_index, information_index, time_index].
    # Example: data[0, 3, :] is the first stock's Close values over time.
    data = np.full((len(tickers), len(INFORMATION), len(timestamps)), np.nan)
    for stock_index, ticker in enumerate(tickers):
        aligned = histories[ticker].reindex(timestamps).reindex(columns=INFORMATION)
        data[stock_index] = aligned.to_numpy(dtype=float).T

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        data=data,
        tickers=np.asarray(tickers),
        information=np.asarray(INFORMATION),
        timestamps=timestamp_index,
    )
    return data


if __name__ == "__main__":
    array = export_price_array(tickers=("AAPL", "MSFT"))
    print(f"Saved array with shape {array.shape} to {DATA_FILE}")
