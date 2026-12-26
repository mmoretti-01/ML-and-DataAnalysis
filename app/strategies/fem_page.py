"""Explore signed payoff weights against a simulated market and a forecast."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import lognorm

from options.black_scholes import call_price
from portfolio.fem import PayoffBasis, expected_payoffs, expected_profit, replicate_portfolio
from .fem_plot import plot_experiment


def price_distribution(mean, volatility, years):
    sigma = volatility * np.sqrt(years)
    return lognorm(s=sigma, scale=mean * np.exp(-sigma**2 / 2))


@st.cache_data(show_spinner=False, max_entries=32)
def forecast_payoffs(basis, mean, volatility, years):
    distribution = price_distribution(mean, volatility, years)
    # A narrow forecast can sit entirely between the integrator's sample points.
    points = distribution.ppf([1e-12, 0.5, 1 - 1e-12])
    return expected_payoffs(basis, distribution, points)


def edit_weights(basis):
    st.markdown("**Payoff heights**")
    st.caption("Edit the weights. Both boundary heights stay at zero. Changing the grid resets the weights.")
    first, second = st.columns(2)
    reset = first.button("Reset triangle")
    clear = second.button("Zero weights")
    if reset or clear or st.session_state.get("fem_basis") != basis:
        st.session_state.fem_basis = basis
        st.session_state.fem_peak = 0.0 if clear else 2000.0
        st.session_state.fem_version = st.session_state.get("fem_version", 0) + 1

    heights = np.minimum(basis.centres - basis.minimum_strike, basis.maximum_strike - basis.centres)
    rows = pd.DataFrame({"Strike": basis.centres, "Weight": heights / heights.max() * st.session_state.fem_peak})
    columns = {"Weight": st.column_config.NumberColumn(required=True, format="%.2f")}
    edited = st.data_editor(rows, disabled=["Strike"], column_config=columns, hide_index=True, width="stretch", key=f"fem_weights_{st.session_state.fem_version}")
    return edited["Weight"].to_numpy()


def render_fem_page():
    st.caption("Start with a triangle or set all weights to zero. A negative weight sells hats at that strike.")
    st.sidebar.subheader("Simulated market")
    spot = st.sidebar.number_input("Current spot", min_value=0.01, value=90000.0)
    market_vol = st.sidebar.number_input("Implied volatility (% annual)", min_value=0.1, max_value=300.0, value=60.0, step=1.0) / 100
    days = st.sidebar.number_input("Days to expiration", min_value=1, max_value=730, value=30)
    years = days / 365
    st.sidebar.caption("Black–Scholes call premiums with zero interest and no trading costs.")

    st.sidebar.subheader("My lognormal forecast")
    if st.sidebar.checkbox("Match market assumptions"):
        mean, forecast_vol = spot, market_vol
        st.sidebar.caption("With identical assumptions, every shape should have zero expected profit.")
    else:
        mean = st.sidebar.number_input("Expected price at expiration", min_value=0.01, value=95000.0)
        forecast_vol = st.sidebar.number_input("Forecast volatility (% annual)", min_value=0.1, max_value=300.0, value=45.0, step=1.0) / 100

    st.sidebar.subheader("Finite element basis")
    low = st.sidebar.number_input("Minimum strike", min_value=0.01, value=60000.0)
    high = st.sidebar.number_input("Maximum strike", min_value=0.01, value=120000.0)
    elements = st.sidebar.number_input("Elements", min_value=2, max_value=200, value=12)
    if low >= high:
        st.warning("Choose a maximum strike above the minimum.")
        return
    basis = PayoffBasis(low, high, elements)
    st.sidebar.caption(f"Element width {basis.h:,.2f} · {elements - 1} editable weights")

    premiums = np.array([call_price(spot, strike, years, 0, market_vol) for strike in basis.strikes])
    g = forecast_payoffs(basis, mean, forecast_vol, years)
    left, right = st.columns([2, 3])
    with left:
        weights = edit_weights(basis)
    with right:
        st.markdown("**Replicating calls**")
        st.caption("Positive quantities buy calls. Negative quantities sell them. Premiums are per unit.")
        calls = pd.DataFrame({"Strike": basis.strikes, "Premium": premiums, "Quantity": basis.B @ weights})
        st.dataframe(calls, hide_index=True, width="stretch", column_config={"Premium": st.column_config.NumberColumn(format="%.2f")})

    portfolio = replicate_portfolio(basis, weights, datetime.now() + timedelta(days=days), premiums)
    profit = expected_profit(basis, weights, premiums, g)
    cost = portfolio.entry_cost()
    # Gross extrema occur at the nodes, including the zero boundaries.
    heights = np.r_[0, weights, 0]
    metrics = st.columns(5)
    metrics[0].metric("Entry cost", f"{cost:,.2f}")
    metrics[1].metric("Expected payoff", f"{weights @ g:,.2f}")
    metrics[2].metric("Expected profit", f"{profit:,.2f}" if abs(profit) >= 0.005 else "0.00")
    metrics[3].metric("Maximum loss", f"{max(0, cost - heights.min()):,.2f}")
    metrics[4].metric("Maximum profit", f"{max(0, heights.max() - cost):,.2f}")

    distribution = price_distribution(mean, forecast_vol, years)
    plot_experiment(basis, weights, distribution, cost, g - basis.B.T @ premiums)
