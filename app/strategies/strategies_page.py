"""Build a portfolio and inspect its profit and loss at expiration."""

from datetime import date, datetime, time, timedelta
from math import inf

import streamlit as st

from .fem_page import render_fem_page
from .portfolio_editor import edit_portfolio
from .visualisation import plot_portfolio


def break_even_label(low, high):
    if low == high:
        return f"{low:,.2f}"
    if high == inf:
        return f"≥ {low:,.2f}"
    return f"{low:,.2f} – {high:,.2f}"


def render_strategies_page():
    mode = st.sidebar.radio("Strategy mode", ("Portfolio editor", "FEM playground"))
    if mode == "FEM playground":
        st.subheader("FEM playground")
        return render_fem_page()
    st.subheader("Strategies")
    ticker = st.sidebar.text_input("Underlying", "BTCUSDT").strip()
    spot = st.sidebar.number_input("Current spot", min_value=0.01, value=90000.0)
    expiry_date = st.sidebar.date_input("Expiration date", date.today() + timedelta(days=30))
    strategy = st.sidebar.selectbox("Strategy", ("Covered call", "Protective put", "Long straddle", "Custom"))
    st.sidebar.caption("Changing strategy replaces the table.")
    if strategy != "Custom":
        st.sidebar.caption("Premiums are examples. Reset to use the current spot for strikes and underlying entry price.")
    if not ticker or not expiry_date:
        st.info("Enter an underlying and expiration date.")
        return

    st.markdown(f"**Positions · {ticker} · {expiry_date:%d %b %Y}**")
    st.caption("Use positive quantities for long positions and negative quantities for shorts. Enter prices per unit. Underlying positions ignore the strike.")
    try:
        portfolio = edit_portfolio(strategy, ticker, spot, datetime.combine(expiry_date, time.min))
    except ValueError as error:
        st.info(str(error))
        return
    if not portfolio.positions:
        st.info("Add a position in the table to see the portfolio statistics.")
        return

    st.markdown("**At expiration**")
    cost, profit, loss = st.columns(3)
    cost.metric("Net entry cost", f"{portfolio.entry_cost():,.2f}")
    max_profit = portfolio.max_profit()
    max_loss = portfolio.max_loss()
    profit.metric("Maximum profit", "Unlimited" if max_profit == inf else f"{max_profit:,.2f}")
    loss.metric("Maximum loss", "Unlimited" if max_loss == inf else f"{max_loss:,.2f}")
    levels = [break_even_label(low, high) for low, high in portfolio.break_even_ranges()]
    st.markdown("**Break-even prices**  " + (" · ".join(levels) or "None"))
    st.caption("A negative entry cost means you receive a credit. All amounts exclude fees and financing.")
    plot_portfolio(portfolio, spot)
