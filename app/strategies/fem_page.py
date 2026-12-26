"""Explore signed payoff weights against a simulated market and a forecast."""

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import lognorm

from options.black_scholes import call_price
from portfolio.fem import PayoffBasis, expected_payoffs
from portfolio.fem.optimisation import constrained_weights, optimal_weights
from .fem_comparison import plot_comparison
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


def reset_weights(basis, zero=False):
    heights = np.minimum(basis.centres - basis.minimum_strike, basis.maximum_strike - basis.centres)
    st.session_state.fem_basis = basis
    st.session_state.fem_manual = np.zeros_like(heights) if zero else 2000 * heights / heights.max()
    st.session_state.fem_initial = None


def manual_weights(basis):
    reset, clear = st.columns(2)
    triangle = reset.button("Reset triangle", width="stretch")
    zero = clear.button("Zero weights", width="stretch")
    if triangle or zero:
        reset_weights(basis, zero)

    # Streamlit replays edits on the initial rows. Keep a separate copy when the editor is hidden.
    if st.session_state.fem_initial is None:
        st.session_state.fem_initial = st.session_state.fem_manual.copy()
        st.session_state.fem_version = st.session_state.get("fem_version", 0) + 1
    key = f"fem_weights_{st.session_state.fem_version}"
    rows = pd.DataFrame({"Strike": basis.centres, "Weight": st.session_state.fem_initial})
    columns = {"Weight": st.column_config.NumberColumn(required=True, format="%.2f")}
    edited = st.data_editor(rows, disabled=["Strike"], column_config=columns, hide_index=True, width="stretch", height=280, key=key)
    st.session_state.fem_manual = edited["Weight"].to_numpy()
    return st.session_state.fem_manual


def optimised_weights(basis, edge, unit_costs, premiums):
    st.session_state.fem_initial = None
    methods = ("Trading limits", "L² norm")
    method = st.radio("Optimisation constraint", methods, index=st.session_state.get("fem_method", 0), horizontal=True, key="fem_method_input")
    st.session_state.fem_method = methods.index(method)
    if method == "Trading limits":
        left, right = st.columns(2)
        quantity = left.number_input("Max calls per strike", min_value=0.0, value=st.session_state.get("fem_quantity", 2.0), step=0.1, key="fem_quantity_input")
        loss = right.number_input("Max loss at expiry", min_value=0.0, value=st.session_state.get("fem_loss", 1000.0), step=100.0, key="fem_loss_input")
        limit = st.checkbox("Limit gross purchase cost", value=st.session_state.get("fem_limit_purchases", False), key="fem_limit_purchases_input")
        st.session_state.fem_limit_purchases = limit
        budget = None
        if limit:
            budget = st.number_input("Max gross purchase cost", min_value=0.0, value=st.session_state.get("fem_budget", 1000.0), step=100.0,
                                     key="fem_budget_input", help="Only purchased calls count. Selling calls does not increase this budget.")
            st.session_state.fem_budget = budget
        st.session_state.fem_quantity = quantity
        st.session_state.fem_loss = loss
        weights = constrained_weights(basis, edge, unit_costs, quantity, loss, premiums=premiums, max_purchase=budget)
        st.caption(f"Largest position: {np.max(np.abs(basis.B @ weights)):.4g} calls. Limits apply to long and short positions. Fractional calls are allowed.")
    else:
        radius = st.number_input("L² norm limit R", min_value=0.0, value=st.session_state.get("fem_radius", 100000.0), step=10000.0, key="fem_limit")
        st.session_state.fem_radius = radius
        weights = optimal_weights(basis, edge, radius)
        st.caption("R controls payoff size. Entry cost and maximum loss are unconstrained.")

    rows = pd.DataFrame({"Strike": basis.strikes, "Payoff height": np.r_[0, weights, 0],
                         "Call quantity": basis.B @ weights, "Unit profit": np.r_[np.nan, edge, np.nan]})
    columns = {"Payoff height": st.column_config.NumberColumn(format="%.2f", help="Gross payoff at this strike, before premiums."),
               "Call quantity": st.column_config.NumberColumn(format="%.5f", help="Positive buys calls, negative sells calls."),
               "Unit profit": st.column_config.NumberColumn(help="Expected profit per unit hat. There are no hats at the outer strikes.")}
    st.dataframe(rows, column_config=columns, hide_index=True, width="stretch", height=280)
    return weights


def show_metrics(basis, weights, cost, payoff, premiums):
    heights = np.r_[0, weights, 0]
    quantities = basis.B @ weights
    left, right = st.columns(2)
    left.metric("Expected profit", f"{payoff - cost:,.2f}", help="Forecast average of your P&L across all expiration prices.")
    right.metric("Net entry cost", f"{cost:,.2f}", help="A negative cost means you receive a credit.")
    left.metric("Gross purchase cost", f"{premiums @ np.maximum(quantities, 0):,.2f}")
    right.metric("Sale proceeds", f"{premiums @ np.maximum(-quantities, 0):,.2f}")
    left.metric("Maximum profit", f"{max(0, heights.max() - cost):,.2f}", help="Best P&L at a single expiration price.")
    right.metric("Maximum loss", f"{max(0, cost - heights.min()):,.2f}")
    left.metric("Expected payoff", f"{payoff:,.2f}")
    right.metric("L² norm", f"{basis.norm(weights):,.2f}")


def render_fem_page():
    mode = st.radio("Weight selection", ("Manual", "Optimal"), horizontal=True, label_visibility="collapsed")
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
    st.sidebar.caption(f"Element width {basis.h:,.2f} · {elements - 1} interior strikes. Changing the grid resets manual weights.")

    premiums = np.array([call_price(spot, strike, years, 0, market_vol) for strike in basis.strikes])
    g = forecast_payoffs(basis, mean, forecast_vol, years)
    unit_costs = basis.B.T @ premiums
    # Identical densities have zero edge. Do not optimise quadrature noise.
    if mean == spot and forecast_vol == market_vol:
        g = unit_costs
    edge = g - unit_costs

    if st.session_state.get("fem_basis") != basis or "fem_manual" not in st.session_state:
        reset_weights(basis)

    inputs, results = st.columns([3, 2], gap="large")
    with inputs:
        if mode == "Manual":
            st.caption("Edit the payoff heights. The two outer strikes stay at zero.")
            weights = manual_weights(basis)
        else:
            try:
                weights = optimised_weights(basis, edge, unit_costs, premiums)
            except ValueError as error:
                st.error(f"Could not optimise the portfolio. {error}")
                return

    cost = weights @ unit_costs
    with results:
        st.markdown(f"**{mode} portfolio**")
        show_metrics(basis, weights, cost, weights @ g, premiums)
        if mode == "Optimal":
            if np.allclose(edge, 0, atol=1e-12):
                st.info("All shapes have effectively zero expected profit. The optimiser returns zero weights.")

    with st.expander("Replicating calls and unit hats"):
        st.caption("Positive quantities buy calls. Negative quantities sell them. Unit profit is the expected profit from one long hat.")
        calls = pd.DataFrame({"Strike": basis.strikes, "Call premium": premiums, "Call quantity": basis.B @ weights,
                              "Unit hat cost": np.r_[np.nan, unit_costs, np.nan], "Unit profit": np.r_[np.nan, edge, np.nan]})
        st.dataframe(calls, hide_index=True, width="stretch")

    distribution = price_distribution(mean, forecast_vol, years)
    market = price_distribution(spot, market_vol, years)
    analysis, comparison = st.tabs(["Portfolio P&L", "Densities & payoff shape"])
    with analysis:
        plot_experiment(basis, weights, distribution, cost, edge)
    with comparison:
        plot_comparison(basis, weights, mode, distribution, market, edge)
