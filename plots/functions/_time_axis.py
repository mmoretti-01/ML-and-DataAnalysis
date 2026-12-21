import numpy as np


def trading_time_positions(ax, timestamps):
    """Give each observed bar equal width and keep a few real time labels."""
    positions = np.arange(len(timestamps))
    tick_positions = np.linspace(0, len(timestamps) - 1, min(8, len(timestamps)), dtype=int)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([timestamps[position].strftime("%b %d\n%H:%M") for position in tick_positions])
    return positions
