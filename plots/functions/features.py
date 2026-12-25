"""Explore the same trailing features used for ML, without requiring future labels."""

from pathlib import Path

import matplotlib.pyplot as plt

from ml.prepare_data import feature_history
from ._time_axis import trading_time_positions


PLOT_DIR = Path(__file__).resolve().parents[1] / "results"
REFERENCES = {"Against price": "spot_price", "Against volatility": "rolling_volatility", "Against signed volatility": "past_signed_semivolatility"}


def feature_label(name):
    return name.replace("_", " ").capitalize().replace("Vwap", "VWAP").replace("Garman klass", "Garman–Klass")


def plot_features(ticker, features, mode, window, interval, data_file, dates=None, normalise=False, compress_gaps=False):
    if mode == "Individual":
        features = features[:1]
    reference = REFERENCES.get(mode)
    columns = list(features)
    if reference and reference not in columns:
        columns.append(reference)
    frame = feature_history(ticker, columns, window, interval, data_file, dates)
    values = frame[list(features)]
    if normalise:
        scale = values.std(ddof=0)
        if (scale == 0).any():
            raise ValueError("A constant feature cannot be normalised. Select a longer date range.")
        values = (values - values.mean()) / scale

    rows = 2 if reference else 1
    fig, axes = plt.subplots(rows, 1, sharex=True, figsize=(12, 7 if reference else 5.5), layout="constrained", squeeze=False)
    ax = axes[-1, 0]
    x = trading_time_positions(ax, frame.index, compress_gaps)
    if reference:
        top = axes[0, 0]
        if reference == "past_signed_semivolatility":
            signed = frame[reference]
            top.fill_between(x, signed.clip(lower=0), color="#008878")
            top.fill_between(x, signed.clip(upper=0), color="#cd543b")
            top.axhline(0, color="0.35", linewidth=0.8)
            top.set_ylabel("Signed semivolatility")
        else:
            top.plot(x, frame[reference], color="#294b68", linewidth=1.2)
            top.set_ylabel("Close price" if reference == "spot_price" else "Rolling volatility")
        top.ticklabel_format(axis="y", useOffset=False)

    for name in features:
        series = values[name]
        if len(features) == 1 and name in ("trade_imbalance", "rolling_trade_imbalance") and not normalise:
            ax.fill_between(x, series, 0, where=series >= 0, interpolate=True, color="#008878", label="More aggressive buying")
            ax.fill_between(x, series, 0, where=series < 0, interpolate=True, color="#cd543b", label="More aggressive selling")
        else:
            ax.plot(x, series, linewidth=1.15, label=feature_label(name))

    if not normalise and all(name.startswith("relative_") for name in features):
        ax.axhline(1, color="0.35", linestyle="--", linewidth=1)
    elif normalise or (values.min() < 0).any():
        ax.axhline(0, color="0.35", linewidth=0.8)

    units = {"average_trade_size": "USDT per trade", "amihud_illiquidity": "Absolute return per million USDT", "vwap_deviation": "Log deviation"}
    unit = units.get(features[0], "Value") if len(features) == 1 else "Value"
    ax.set_ylabel("Z-score" if normalise else unit)
    period = f"{frame.index[0]:%d %b %Y} – {frame.index[-1]:%d %b %Y}"
    axis_label = "Observed bars (UTC, gaps compressed)" if compress_gaps else "Time (UTC)"
    ax.set_xlabel(f"{axis_label}  ·  {period}")
    if len(features) > 1 or ax.collections:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9)
    for panel in axes[:, 0]:
        panel.grid(True, color="0.9", linewidth=0.7)
        panel.spines[["top", "right"]].set_visible(False)
        panel.margins(x=0.01)

    title = feature_label(features[0]) if len(features) == 1 else "Feature comparison"
    fig.suptitle(f"{ticker}  ·  {title}    |    {interval} bars  ·  {window}-bar lookback", fontsize=15)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_file = PLOT_DIR / f"{ticker.lower()}_features_{mode.lower().replace(' ', '_')}.png"
    fig.savefig(plot_file, dpi=160, facecolor="white")
    plt.close(fig)
    return plot_file
