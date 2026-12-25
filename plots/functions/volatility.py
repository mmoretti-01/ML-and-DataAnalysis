from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data.market_data import MarketData
from data.time_utils import interval_to_minutes
from analysis import rolling_semivolatility, rolling_volatility, simple_returns
from ._time_axis import trading_time_positions


PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_DIR / "data" / "local" / "stock_data.npz"
PLOT_DIR = PROJECT_DIR / "plots" / "results"


def plot_volatility(ticker, window=60, interval="1m", data_file=DATA_FILE, compress_gaps=True, show_semivolatility=True):
    market = MarketData(data_file)
    timestamps = market.timestamps
    prices = market.close(ticker)
    valid = np.isfinite(prices)
    timestamps = timestamps[valid]
    returns = simple_returns(prices[valid])
    if interval.endswith(("m", "h")):
        duration = timedelta(minutes=interval_to_minutes(interval))
        gaps = timestamps[1:] - timestamps[:-1] != duration
        returns[gaps] = np.nan

    volatility = rolling_volatility(returns, window) * 100

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150, layout="constrained")
    positions = trading_time_positions(ax, timestamps, compress_gaps)
    ax.plot(positions[window:], volatility, color="C0", linewidth=1.5, label="Standard volatility")
    if show_semivolatility:
        positive_volatility = rolling_semivolatility(returns, window, "positive") * 100
        negative_volatility = rolling_semivolatility(returns, window, "negative") * 100
        ax.plot(positions[window:], positive_volatility, color="C2", linewidth=1.5, label="Upside semivolatility")
        ax.plot(positions[window:], negative_volatility, color="C3", linewidth=1.5, label="Downside semivolatility")
        ax.legend(loc="upper right", frameon=True, fancybox=True, fontsize=9)

    ax.set_title(f"{ticker} Rolling Volatility ({window} returns)", fontsize=16, pad=14)
    ax.set_xlabel("Observed bars (UTC; gaps compressed)" if compress_gaps else "Elapsed time (UTC)", fontsize=11)
    ax.set_ylabel(f"Rolling standard deviation of {interval} returns (%)", fontsize=11)
    ax.grid(True, color="0.88", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    suffix = "volatility" if show_semivolatility else "volatility_only"
    plot_file = PLOT_DIR / f"{ticker.lower()}_{suffix}.png"
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return plot_file
