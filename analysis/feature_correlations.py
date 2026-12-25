"""Feature maps with rows at t and columns at t + delay."""

import numpy as np

from analysis.correlation import rolling_correlation


def correlation_inputs(frame, method):
    if method == "Spearman":
        frame = frame.rank()
    values = frame.to_numpy(dtype=float)
    return np.ascontiguousarray((values - values.mean(axis=0)).T)


def correlation_matrix(frame, method="Pearson", future=None):
    """Rows are current features, columns are later features. Each pair uses one C++ window."""
    current = correlation_inputs(frame, method)
    later = current if future is None else correlation_inputs(future, method)
    matrix = np.full((len(current), len(later)), np.nan)

    columns = np.flatnonzero(np.ptp(later, axis=1) > 0)
    for i in np.flatnonzero(np.ptp(current, axis=1) > 0):
        for j in columns:
            if future is None and j < i:
                matrix[i, j] = matrix[j, i]
                continue
            coefficient = rolling_correlation(current[i], later[j], len(frame))[0]
            matrix[i, j] = np.clip(coefficient, -1, 1)
    return matrix


def matched_correlation(frame, method, delay):
    if not delay:
        return correlation_matrix(frame, method), len(frame)

    # Exact times prevent missing candles or overnight gaps from changing the delay.
    times = frame.index.intersection(frame.index - delay)
    if len(times) < 2:
        return None, len(times)
    return correlation_matrix(frame.loc[times], method, frame.loc[times + delay]), len(times)


def window_correlations(history, method, delay, duration, bar):
    """Split the timeline before matching, so pairs never cross a block boundary."""
    start = history.index[0]
    end = history.index[-1] + bar
    blocks = []
    sizes = []
    while start + duration <= end:
        left, right = history.index.searchsorted([start, start + duration])
        block = history.iloc[left:right].dropna()
        if len(block) >= 3:
            matrix, pairs = matched_correlation(block, method, delay)
            if pairs >= 3:
                blocks.append(matrix)
                sizes.append(pairs)
        start += duration
    return np.asarray(blocks), sizes
