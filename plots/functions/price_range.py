from pathlib import Path

import matplotlib.pyplot as plt

from data.market_data import MarketData
from analysis import high_low_range
from ._time_axis import trading_time_positions


PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_DIR / "data" / "local" / "stock_data.npz"
PLOT_DIR = PROJECT_DIR / "plots" / "results"


def plot_high_low_range(ticker, interval="1h", data_file=DATA_FILE, compress_gaps=True):
    market = MarketData(data_file)
    timestamps = market.timestamps
    candles = market.candles(ticker)
    price_range = high_low_range(candles["High"], candles["Low"])

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150, layout="constrained")
    positions = trading_time_positions(ax, timestamps, compress_gaps)
    ax.plot(
        positions,
        price_range,
        color="C0",
        linewidth=1.5,
        label=f"{ticker} High − Low",
    )
    ax.set_title(f"{ticker} High–Low Range ({interval})", fontsize=16, pad=14)
    ax.set_xlabel("Observed bars (UTC; gaps compressed)" if compress_gaps else "Elapsed time (UTC)", fontsize=11)
    ax.set_ylabel("Price range", fontsize=11)
    ax.grid(True, color="0.88", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    ax.legend(loc="upper right", frameon=True, fancybox=True, fontsize=9)

    plot_file = PLOT_DIR / f"{ticker.lower()}_high_low_range.png"
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return plot_file
