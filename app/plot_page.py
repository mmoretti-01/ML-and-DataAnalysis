"""Plot controls and plot execution."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import streamlit as st

from data.providers.binance import DATA_FILE as CRYPTO_DATA_FILE
from data.providers.yahoo import DATA_FILE as STOCK_DATA_FILE
from plots import (
    compare_stocks,
    plot_high_low,
    plot_high_low_range,
    plot_returns,
    plot_rolling_correlation,
    plot_stock,
    plot_volatility,
)

from common import PLOT_OPTIONS, scaled_progress, slider_with_number


def run_plot(market, plot_kind, ticker, second_ticker, interval, window):
    tickers = (ticker, second_ticker) if plot_kind in {"compare_stocks", "plot_rolling_correlation"} else (ticker,)
    data_file = STOCK_DATA_FILE if market == "Stocks" else CRYPTO_DATA_FILE

    compress_gaps = market == "Stocks"
    if plot_kind == "plot_stock":
        return plot_stock(ticker, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind == "compare_stocks":
        return compare_stocks(tickers, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind == "plot_high_low":
        return plot_high_low(ticker, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind == "plot_returns":
        return plot_returns(ticker, interval, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind == "plot_high_low_range":
        return plot_high_low_range(ticker, interval, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind in {"plot_volatility", "plot_volatility_only"}:
        return plot_volatility(ticker, window, interval, data_file=data_file, compress_gaps=compress_gaps, show_semivolatility=plot_kind == "plot_volatility")
    return plot_rolling_correlation(ticker, second_ticker, window, interval, data_file=data_file, compress_gaps=compress_gaps)


def render_plot_page(market, tickers, archive_info=None):
    available_plots = PLOT_OPTIONS if len(tickers) > 1 else {label: kind for label, kind in PLOT_OPTIONS.items() if kind not in {"compare_stocks", "plot_rolling_correlation"}}
    with st.sidebar.expander("Plot setup", expanded=True):
        plot_label = st.selectbox("Plot", tuple(available_plots))
        plot_kind = available_plots[plot_label]
        default_index = tickers.index("NVDA") if market == "Stocks" and "NVDA" in tickers else 0
        ticker = st.selectbox("Ticker", tickers, index=default_index)
        second_ticker = ticker
        if plot_kind in {"compare_stocks", "plot_rolling_correlation"}:
            available_second = tuple(item for item in tickers if item != ticker)
            second_ticker = st.selectbox("Second ticker", available_second)
    with st.sidebar.expander("Data range", expanded=True):
        interval = archive_info["interval"]
        st.caption(f"Using saved archive: {archive_info['start'][:10]} to {archive_info['end'][:10]} · {len(tickers)} ticker(s) · change it on the Archive page.")
    window = 30
    if plot_kind in {"plot_volatility", "plot_volatility_only", "plot_rolling_correlation"}:
        with st.sidebar.expander("Plot settings", expanded=True):
            window = slider_with_number("Rolling window (bars)", min_value=2, max_value=500, value=30, key="plot_window")

    if st.button("Run plot", type="primary"):
        log = StringIO()
        progress_bar = st.progress(0, text="Starting plot…")
        status = st.empty()
        try:
            with st.spinner("Creating plot from saved market data…"), redirect_stdout(log), redirect_stderr(log):
                plot_file = run_plot(market, plot_kind, ticker, second_ticker, interval, window)
            scaled_progress(progress_bar, status, 0, 1)(0.84, "Rendering plot")
            st.success("Plot complete")
            st.image(str(plot_file), caption=Path(plot_file).name, width="stretch")
            scaled_progress(progress_bar, status, 0, 1)(1, "Complete")
        except Exception as error:
            st.error(f"The plot could not be completed: {error}")
        output = log.getvalue().strip()
        if output:
            with st.expander("Python output"):
                st.code(output)
