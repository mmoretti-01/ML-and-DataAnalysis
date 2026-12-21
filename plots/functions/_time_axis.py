import numpy as np


def trading_time_positions(ax, timestamps, compress_gaps=True):
    """Plot observed bars equally spaced or at their actual elapsed times."""
    if compress_gaps:
        positions = np.arange(len(timestamps))
    else:
        positions = np.array([(timestamp - timestamps[0]).total_seconds() for timestamp in timestamps])

    tick_indexes = np.linspace(0, len(timestamps) - 1, min(8, len(timestamps)), dtype=int)
    ax.set_xticks(positions[tick_indexes])
    ax.set_xticklabels([timestamps[index].strftime("%b %d\n%H:%M") for index in tick_indexes])
    return positions
