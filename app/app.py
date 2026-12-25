"""Streamlit entry point for plots, machine learning, and options."""

from pathlib import Path
import sys

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(1, str(PROJECT_DIR))

from archive_page import render_archive_page
from correlation_page import render_correlation_page
from common import read_archive_info
from ml_page import render_ml_page
from options_page import render_options_page
from plot_page import render_plot_page
from strategies.strategies_page import render_strategies_page
from data.providers.binance import DATA_FILE as CRYPTO_DATA_FILE
from data.providers.yahoo import DATA_FILE as STOCK_DATA_FILE


st.set_page_config(page_title="No Idea", page_icon="📈", layout="wide")
st.title("No Idea")
st.caption("Explore market data, compare features, train models or price options.")

mode = st.sidebar.radio("Analysis", ("Plot", "Correlations", "Machine learning", "Options", "Strategies", "Archive"))
if mode == "Strategies":
    render_strategies_page()
    st.stop()

if mode == "Archive":
    render_archive_page()
    st.stop()

market = st.sidebar.selectbox("Market", ("Stocks", "Crypto")) if mode != "Options" else "Crypto"
archive_info = None
if mode != "Options":
    data_file = STOCK_DATA_FILE if market == "Stocks" else CRYPTO_DATA_FILE
    if not data_file.exists():
        st.error(f"No saved {market.lower()} data. Open the Archive page and update it first.")
        st.stop()
    archive_info = read_archive_info(data_file, infer_interval=mode in ("Plot", "Correlations"))
    if archive_info["inferred"]:
        st.caption(f"Plot interval inferred from the most common timestamp spacing ({archive_info['interval']}).")
    if not archive_info["interval"]:
        st.error("This archive needs an interval label. Open the Archive page and rebuild it.")
        st.stop()
    tickers = archive_info["tickers"]
    if not tickers:
        st.error("The archive contains no tickers. Open the Archive page and update it.")
        st.stop()

if mode == "Plot":
    render_plot_page(market, tickers, archive_info)
elif mode == "Correlations":
    render_correlation_page(data_file, archive_info)
elif mode == "Machine learning":
    render_ml_page(market, tickers, archive_info)
else:
    render_options_page()
