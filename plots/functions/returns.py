from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import simple_returns
from ._time_axis import trading_time_positions


PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_DIR / "data" / "stock_data.npz"
PLOT_DIR = PROJECT_DIR / "plots" / "results"


def plot_returns(ticker, interval="1h"):
    with np.load(DATA_FILE, allow_pickle=False) as exported:
        data = exported["data"]
        stock_names = exported["tickers"].astype(str).tolist()
        info_names = exported["information"].astype(str).tolist()
        timestamps = [datetime.fromisoformat(value) for value in exported["timestamps"]]

    stock_index = stock_names.index(ticker)
    close_index = info_names.index("Close")
    returns = simple_returns(data[stock_index, close_index, :]) * 100

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150, layout="constrained")
    positions = trading_time_positions(ax, timestamps)
    ax.hlines(
        returns,
        positions[:-1],
        positions[1:],
        color="C0",
        linewidth=1.5,
        label=f"{ticker} return",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"{ticker} Simple Returns ({interval})", fontsize=16, pad=14)
    ax.set_xlabel("Trading time (UTC; closed-market gaps compressed)", fontsize=11)
    ax.set_ylabel(f"Return per {interval} (%)", fontsize=11)
    ax.grid(True, color="0.88", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    ax.legend(loc="upper right", frameon=True, fancybox=True, fontsize=9)

    plot_file = PLOT_DIR / f"{ticker.lower()}_returns.png"
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return plot_file
