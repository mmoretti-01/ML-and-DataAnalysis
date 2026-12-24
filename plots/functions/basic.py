from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ._time_axis import trading_time_positions


PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_DIR / "data" / "local" / "stock_data.npz"
PLOT_DIR = PROJECT_DIR / "plots" / "results"


def _plot(tickers, information, title, normalize=False, data_file=DATA_FILE, compress_gaps=True):
    with np.load(data_file, allow_pickle=False) as exported:
        data = exported["data"]
        stock_names = exported["tickers"].astype(str).tolist()
        info_names = exported["information"].astype(str).tolist()
        timestamps = [datetime.fromisoformat(value) for value in exported["timestamps"]]

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150, layout="constrained")
    positions = trading_time_positions(ax, timestamps, compress_gaps)
    line_styles = ["-", "--", ":", "-."]

    for stock_number, ticker in enumerate(tickers):
        stock_index = stock_names.index(ticker)
        for info_number, info in enumerate(information):
            info_index = info_names.index(info)
            values = data[stock_index, info_index, :]
            if normalize:
                values = values / values[np.isfinite(values)][0] * 100

            ax.plot(
                positions,
                values,
                color=f"C{stock_number}",
                linestyle=line_styles[info_number],
                linewidth=1.8,
                label=f"{ticker} · {info}",
            )

    ax.set_title(title, fontsize=16, pad=14)
    ax.set_xlabel("Observed bars (UTC; gaps compressed)" if compress_gaps else "Elapsed time (UTC)", fontsize=11)
    ax.set_ylabel("Index (first value = 100)" if normalize else "Price", fontsize=11)
    ax.grid(True, color="0.88", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    ax.legend(loc="upper right", frameon=True, fancybox=True, fontsize=9)

    plot_file = PLOT_DIR / f"{title.lower().replace(' ', '_')}.png"
    fig.savefig(plot_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return plot_file


def plot_stock(ticker, information="Close", data_file=DATA_FILE, compress_gaps=True):
    """Plot one information series for one stock."""
    return _plot([ticker], [information], f"{ticker} {information}", data_file=data_file, compress_gaps=compress_gaps)


def compare_stocks(tickers, information="Close", data_file=DATA_FILE, compress_gaps=True):
    """Compare one information series across stocks, rebased to 100."""
    return _plot(tickers, [information], f"Compare {information}", normalize=True, data_file=data_file, compress_gaps=compress_gaps)


def plot_high_low(ticker, data_file=DATA_FILE, compress_gaps=True):
    """Plot a stock's High and Low values together."""
    return _plot([ticker], ["High", "Low"], f"{ticker} High and Low", data_file=data_file, compress_gaps=compress_gaps)
