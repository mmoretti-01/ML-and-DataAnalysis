"""Same-time and lagged correlations between selected ML inputs."""

from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from analysis.feature_correlations import correlation_matrix, matched_correlation, window_correlations
from data.time_utils import interval_to_minutes
from common import ML_FEATURES, slider_with_number
from ml.prepare_data import feature_history
from plots.functions.features import feature_label


def draw_map(matrix, features, lag=0, spread=None):
    labels = [feature_label(name) for name in features]
    size = len(labels)
    width = 3 + size * (0.95 if spread is not None else 0.69)
    fig, ax = plt.subplots(figsize=(max(7, width), max(6, width - 1)), layout="constrained")
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r", interpolation="nearest")
    ax.set_xticks(range(size), labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(size), labels)
    offset = f" + {lag} {'bar' if lag == 1 else 'bars'}" if lag else ""
    ax.set_xlabel(f"Columns · time t{offset}", labelpad=12)
    ax.set_ylabel("Rows · time t", labelpad=12)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_facecolor("#e3e7ed")
    if spread is None:
        for (row, col), value in np.ndenumerate(matrix):
            text = f"{value:z.3f}" if np.isfinite(value) else "—"
            color = "white" if abs(value) >= 0.6 else "#182738"
            ax.text(col, row, text, ha="center", va="center", color=color, fontsize=9)
    else:
        draw_triangles(ax, matrix, spread)
    fig.colorbar(image, ax=ax, shrink=0.78, ticks=[-1, -0.5, 0, 0.5, 1], label="Mean correlation" if spread is not None else "Correlation")
    return fig


def draw_triangles(ax, means, spread):
    # The upper left retains the mean colour. Overlay the lower right with the spread.
    limit = max(0.1, np.nan_to_num(spread).max())
    scale = plt.cm.ScalarMappable(plt.Normalize(0, limit), cmap="Purples")
    for (row, col), mean in np.ndenumerate(means):
        std = spread[row, col]
        if not np.isfinite(std):
            ax.text(col, row, "—", ha="center", va="center")
            continue
        x = [col + 0.5, col + 0.5, col - 0.5]
        y = [row - 0.5, row + 0.5, row + 0.5]
        ax.fill(x, y, facecolor=scale.to_rgba(std), edgecolor="white", linewidth=0.6)
        ax.text(col - 0.18, row - 0.25, f"{mean:z.2f}", ha="center", va="center", fontsize=8, color="white" if abs(mean) > 0.6 else "black")
        ax.text(col + 0.18, row + 0.25, f"{std:.2f}", ha="center", va="center", fontsize=8, color="white" if scale.norm(std) > 0.6 else "black")
    ax.figure.colorbar(scale, ax=ax, shrink=0.78, label="Standard deviation")


def render_correlation_page(data_file, archive):
    st.header("Correlations")
    st.caption("Read from row to column. Blue indicates negative correlation and red indicates positive correlation.")
    options = ML_FEATURES + archive["candle_features"]
    defaults = ("simple_return", "rolling_volatility", "past_signed_semivolatility", "parkinson_volatility", "garman_klass_volatility", "relative_volume", "trade_imbalance", "rolling_trade_imbalance")
    first = date.fromisoformat(archive["start"][:10])
    last = date.fromisoformat(archive["end"][:10])
    with st.sidebar.expander("Correlation settings", expanded=True):
        ticker = st.selectbox("Ticker", archive["tickers"])
        method = st.radio("Correlation", ("Pearson", "Spearman"), horizontal=True, help="Pearson compares values linearly. Spearman compares ranks.")
        dates = st.date_input("Date range (UTC)", (first, last), min_value=first, max_value=last)
        window = slider_with_number("Shared lookback (bars)", 2, 500, 30, "map_window")
        features = st.multiselect("Features", options, default=[name for name in defaults if name in options], format_func=feature_label)

    if len(dates) != 2 or len(features) < 2:
        st.info("Select two dates and at least two features.")
        return
    try:
        history = feature_history(ticker, features, window, archive["interval"], data_file, dates)
    except ValueError as error:
        st.warning(str(error))
        return

    # Every pair uses exactly the same timestamps, including after the lookback.
    history = history.replace([np.inf, -np.inf], np.nan)
    frame = history.dropna()
    if len(frame) < 2:
        st.warning("Too few shared observations. Extend the date range or shorten the lookback.")
        return
    interval = archive["interval"]
    st.caption(f"{ticker} · {method} · {interval} bars · {window}-bar feature lookback · {dates[0]} to {dates[1]} UTC")
    bar = timedelta(minutes=interval_to_minutes(interval))
    same, different, stability = st.tabs(["Same time", "Different time", "Time dependence"])
    with same:
        st.caption(f"{len(frame):,} shared timestamps. Both axes use time t.")
        show_map(correlation_matrix(frame, method), features)
        st.caption("A strong correlation can flag redundant inputs. Compare forecasts with and without each feature on later data before dropping either.")

    with different:
        lag = st.number_input("Time difference (bars)", min_value=1, value=1, step=1)
        explain_delay(lag, bar, window)
        matrix, pairs = matched_correlation(frame, method, lag * bar)
        if pairs < 2:
            st.warning("Too few matching timestamps. Shorten the delay or extend the date range.")
        else:
            st.caption(f"{pairs:,} matched pairs. The diagonal shows each feature’s autocorrelation.")
            show_map(matrix, features, lag)

    with stability:
        days = st.number_input("Correlation window (days)", 1, 3650, 30 if interval == "1d" else 7)
        lag = st.number_input("Time difference (bars)", 0, 1000000, window, key="stability_lag")
        explain_delay(lag, bar, window)
        duration = timedelta(days=days)
        if duration < (lag + 3) * bar:
            st.warning("Each block needs at least three matched pairs. Increase the correlation window or shorten the delay.")
            return
        st.caption("Upper left shows the mean correlation. Lower right shows its sample standard deviation across non-overlapping blocks. Each block has equal weight.")
        if st.button("Calculate time dependence", type="primary"):
            blocks, sizes = window_correlations(history, method, lag * bar, duration, bar)
            if len(blocks) < 2:
                st.warning("Choose a longer history or shorter blocks. At least two complete blocks with three or more matched pairs each are needed.")
                return
            st.caption(f"{len(blocks)} usable blocks · {min(sizes):,} to {max(sizes):,} pairs per block. Incomplete final blocks and blocks with fewer than three pairs are skipped.")
            show_map(blocks.mean(axis=0), features, lag, blocks.std(axis=0, ddof=1))


def explain_delay(lag, bar, window):
    if not lag:
        st.caption("Rows and columns are observed at the same time.")
        return
    minutes = lag * bar // timedelta(minutes=1)
    st.caption(f"Rows are observed at t. Columns are observed {minutes:,} {'minute' if minutes == 1 else 'minutes'} later.")
    if 0 < lag < window:
        st.caption(f"Two {window}-bar rolling windows overlap by {window - lag} of {window} bars. This overlap can inflate correlations.")


def show_map(matrix, features, lag=0, spread=None):
    fig = draw_map(matrix, features, lag, spread)
    st.pyplot(fig)
    plt.close(fig)
    if np.isnan(matrix).any():
        st.caption("A dash indicates undefined correlation because a feature is constant.")
