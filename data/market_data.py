"""Read one saved market archive and access its candles by ticker."""

from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from data.time_utils import days_to_bars, interval_to_minutes


class MarketData:
    def __init__(self, data_file):
        self.path = Path(data_file)
        with np.load(self.path, allow_pickle=False) as saved:
            self.tickers = saved["tickers"].astype(str).tolist()
            self.information = saved["information"].astype(str).tolist()
            self.interval = str(saved["interval"].item()) if "interval" in saved else ""

    @cached_property
    def timestamp_strings(self):
        with np.load(self.path, allow_pickle=False) as saved:
            return saved["timestamps"]

    @cached_property
    def timestamps(self):
        return pd.to_datetime(self.timestamp_strings, utc=True)

    @cached_property
    def data(self):
        # The archive page can read metadata without decompressing every candle.
        with np.load(self.path, allow_pickle=False) as saved:
            return saved["data"]

    @property
    def bars_per_day(self):
        """Number of bars in 24 hours, independent of market opening hours."""
        return days_to_bars(1, interval_to_minutes(self.interval))

    def infer_interval(self):
        """Estimate the bar spacing for plots of older archives."""
        if len(self.timestamps) < 2:
            return ""
        minutes = int(self.timestamps.to_series().diff().mode().iloc[0].total_seconds() / 60)
        if minutes > 0 and 1440 % minutes == 0:
            return "1d" if minutes == 1440 else f"{minutes}m"
        return ""

    def candles(self, ticker):
        values = self.data[self.tickers.index(ticker)].T
        return pd.DataFrame(values, index=self.timestamps, columns=self.information)

    def close(self, ticker):
        return self.candles(ticker)["Close"]

    def volume(self, ticker):
        return self.candles(ticker)["Volume"]

    def returns(self, ticker):
        """Simple returns indexed by the later timestamp of each price pair."""
        # Only the analysis package needs the compiled C++ library.
        from analysis.returns import simple_returns

        return pd.Series(simple_returns(self.close(ticker)), index=self.timestamps[1:], name="simple_return")
