"""Streamlit entry point for plots, machine learning, and options."""

from pathlib import Path
import sys

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.common import CRYPTO_TICKERS, STOCK_TICKERS
from app.ml_page import render_ml_page
from app.options_page import render_options_page
from app.plot_page import render_plot_page


st.set_page_config(page_title="No Idea", page_icon="📈", layout="wide")
st.title("No Idea")
st.caption("Choose a plot, ML analysis, or options calculation.")

mode = st.sidebar.radio("Analysis", ("Plot", "Machine learning", "Options"))
market = st.sidebar.selectbox("Market", ("Stocks", "Crypto")) if mode != "Options" else "Crypto"
tickers = STOCK_TICKERS if market == "Stocks" else CRYPTO_TICKERS

if mode == "Plot":
    render_plot_page(market, tickers)
elif mode == "Machine learning":
    render_ml_page(market, tickers)
else:
    render_options_page()
