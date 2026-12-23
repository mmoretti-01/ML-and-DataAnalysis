"""Plot controls and plot execution."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import streamlit as st

from data.crypto_data_export import DATA_FILE as CRYPTO_DATA_FILE
from data.crypto_data_export import export_crypto_price_array
from data.data_export import DATA_FILE as STOCK_DATA_FILE
from data.data_export import export_price_array
from plots import (
    compare_stocks,
    plot_high_low,
    plot_high_low_range,
    plot_returns,
    plot_rolling_correlation,
    plot_stock,
    plot_volatility,
)

from app.common import PLOT_OPTIONS, history_limit, scaled_progress, slider_with_number


def run_plot(market, plot_kind, ticker, second_ticker, interval, days, window, progress_callback=None):
    tickers = (ticker, second_ticker) if plot_kind in {"compare_stocks", "plot_rolling_correlation"} else (ticker,)
    data_file = STOCK_DATA_FILE if market == "Stocks" else CRYPTO_DATA_FILE

    if market == "Stocks":
        export_price_array(tickers=tickers, days=days, interval=interval, progress_callback=progress_callback)
    else:
        export_crypto_price_array(tickers=tickers, days=days, interval=interval, progress_callback=progress_callback)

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
    if plot_kind == "plot_volatility":
        return plot_volatility(ticker, window, interval, data_file=data_file, compress_gaps=compress_gaps)
    return plot_rolling_correlation(ticker, second_ticker, window, interval, data_file=data_file, compress_gaps=compress_gaps)


def render_plot_page(market, tickers):
    interval_options = ("1m", "5m", "15m", "30m", "1h", "1d")
    with st.sidebar.expander("Plot setup", expanded=True):
        plot_label = st.selectbox("Plot", tuple(PLOT_OPTIONS))
        plot_kind = PLOT_OPTIONS[plot_label]
        ticker = st.selectbox("Ticker", tickers, index=tickers.index("NVDA") if market == "Stocks" else 0)
        second_ticker = ticker
        if plot_kind in {"compare_stocks", "plot_rolling_correlation"}:
            available_second = tuple(item for item in tickers if item != ticker)
            second_ticker = st.selectbox("Second ticker", available_second)
    with st.sidebar.expander("Data range", expanded=True):
        interval = st.selectbox("Bar interval", interval_options, index=0)
        max_days = history_limit(market, interval)
        days = slider_with_number("History (days)", min_value=1, max_value=max_days, value=min(6 if market == "Stocks" else 40, max_days), key="plot_history_days")
    window = 30
    if plot_kind in {"plot_volatility", "plot_rolling_correlation"}:
        with st.sidebar.expander("Plot settings", expanded=True):
            window = slider_with_number("Rolling window (bars)", min_value=2, max_value=500, value=30, key="plot_window")

    if st.button("Run plot", type="primary"):
        log = StringIO()
        progress_bar = st.progress(0, text="Starting plot…")
        status = st.empty()
        report_progress = scaled_progress(progress_bar, status, 0.02, 0.78)
        try:
            with st.spinner("Fetching data and creating plot…"), redirect_stdout(log), redirect_stderr(log):
                plot_file = run_plot(market, plot_kind, ticker, second_ticker, interval, days, window, progress_callback=report_progress)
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
