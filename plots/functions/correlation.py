from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data.market_data import MarketData
from data.time_utils import interval_to_minutes
from analysis import rolling_correlation
from ._time_axis import trading_time_positions


PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_DIR / "data" / "local" / "stock_data.npz"
PLOT_DIR = PROJECT_DIR / "plots" / "results"


def plot_rolling_correlation(first_ticker, second_ticker, window=60, interval="1m", data_file=DATA_FILE, compress_gaps=True):
    """Plot the rolling correlation of two stocks' simple returns."""
    market = MarketData(data_file)
    timestamps = market.timestamps
    first_returns = market.returns(first_ticker).to_numpy(copy=True)
    second_returns = market.returns(second_ticker).to_numpy(copy=True)
    if interval.endswith(("m", "h")):
        duration = timedelta(minutes=interval_to_minutes(interval))
        gaps = timestamps[1:] - timestamps[:-1] != duration
        first_returns[gaps] = np.nan
        second_returns[gaps] = np.nan

    correlation = rolling_correlation(first_returns, second_returns, window)

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150, layout="constrained")
    positions = trading_time_positions(ax, timestamps, compress_gaps)
    ax.plot(
        positions[window:],
        correlation,
        color="C0",
        linewidth=1.6,
        label=f"{first_ticker} and {second_ticker}",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(
        f"Rolling Return Correlation ({first_ticker} and {second_ticker}, {window} returns)",
        fontsize=16,
        pad=14,
    )
    ax.set_xlabel("Observed bars (UTC; gaps compressed)" if compress_gaps else "Elapsed time (UTC)", fontsize=11)
    ax.set_ylabel("Pearson correlation", fontsize=11)
    ax.grid(True, color="0.88", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    ax.legend(loc="upper right", frameon=True, fancybox=True, fontsize=9)

    plot_file = PLOT_DIR / f"{first_ticker.lower()}_{second_ticker.lower()}_rolling_correlation.png"
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return plot_file
