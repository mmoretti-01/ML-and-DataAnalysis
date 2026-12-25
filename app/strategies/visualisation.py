"""Interactive payoff and profit curves at expiration."""

from math import isfinite

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from portfolio import EuropeanCall, EuropeanPut


def add_positions(fig, portfolio, prices):
    for i, position in enumerate(portfolio.positions, start=1):
        instrument = position.instrument
        name = type(instrument).__name__.replace("European", "")
        label = f"{i}. {position.quantity:+g} {name}"
        if isinstance(instrument, (EuropeanCall, EuropeanPut)):
            label += f" @ {instrument.strike:,.2f}"
        fig.add_scatter(x=prices, y=[position.pnl(s) for s in prices], name=label, mode="lines", line_width=1.5)


def add_break_even_points(fig, ranges, spot_min, spot_max):
    for low, high in ranges:
        if high < spot_min or low > spot_max:
            continue
        ends = [low] if low == high else [max(low, spot_min), min(high, spot_max)]
        fig.add_scatter(x=ends, y=[0] * len(ends), mode="lines+markers", name="Break-even", showlegend=False,
                        line=dict(color="#8194ab", width=4), marker=dict(color="white", size=9, line=dict(color="#334155", width=2)))


def plot_portfolio(portfolio, spot):
    strikes = {p.instrument.strike for p in portfolio.positions if isinstance(p.instrument, (EuropeanCall, EuropeanPut))}
    ranges = portfolio.break_even_ranges()
    levels = {price for pair in ranges for price in pair if isfinite(price)}
    anchors = {spot, *strikes, *levels}

    st.sidebar.subheader("Chart range")
    padding = 0.15 * spot
    spot_min = max(0.0, min(anchors) - padding)
    spot_max = max(anchors) + padding
    if not st.sidebar.checkbox("Automatic range", value=True):
        spot_min = st.sidebar.number_input("Minimum spot price", min_value=0.0, value=spot_min, key="strategy_min")
        spot_max = st.sidebar.number_input("Maximum spot price", min_value=0.0, value=spot_max, key="strategy_max")
        if spot_min >= spot_max:
            st.warning("Choose a maximum spot price above the minimum.")
            return

    st.subheader("Profit and loss at expiration")
    first, second, third, fourth = st.columns(4)
    show_pnl = first.checkbox("Portfolio P&L", value=True)
    show_shading = first.checkbox("Profit/loss shading", value=True, disabled=not show_pnl)
    show_payoff = second.checkbox("Portfolio payoff")
    show_legs = second.checkbox("Individual legs")
    show_break_even = third.checkbox("Break-even points", value=True, disabled=not show_pnl)
    show_strikes = third.checkbox("Strikes")
    show_spot = fourth.checkbox("Current spot", value=True)
    if not (show_pnl or show_payoff or show_legs):
        st.info("Select a portfolio or individual curve to display.")
        return

    # Include every corner and zero crossing, plus extra prices for hovering.
    prices = set(np.linspace(spot_min, spot_max, 401))
    prices.update(s for s in anchors if spot_min <= s <= spot_max)
    prices = sorted(prices)
    fig = go.Figure()
    if show_pnl:
        pnl = [portfolio.pnl(s) for s in prices]
        if show_shading:
            for values, colour in [(np.maximum(pnl, 0), "rgba(16,185,129,0.20)"), (np.minimum(pnl, 0), "rgba(239,68,68,0.20)")]:
                fig.add_scatter(x=prices, y=values, mode="lines", line_width=0, fill="tozeroy", fillcolor=colour, hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=prices, y=pnl, name="Portfolio P&L", mode="lines", line=dict(color="#3284ef", width=3))
    if show_payoff:
        fig.add_scatter(x=prices, y=[portfolio.payoff(s) for s in prices], name="Portfolio payoff", mode="lines", line=dict(color="#d69a33", dash="dash"))
    if show_legs:
        add_positions(fig, portfolio, prices)
    if show_strikes:
        for strike in strikes:
            if spot_min <= strike <= spot_max:
                fig.add_vline(x=strike, line_dash="dot", line_color="#94a3b8", annotation_text=f"K {strike:,.2f}", annotation_position="bottom right")
    if show_spot and spot_min <= spot <= spot_max:
        fig.add_vline(x=spot, line_dash="dash", line_color="#8994a5", annotation_text=f"Spot {spot:,.2f}")
    if show_pnl and show_break_even:
        add_break_even_points(fig, ranges, spot_min, spot_max)

    fig.update_traces(line_simplify=False)
    fig.update_xaxes(title="Underlying price at expiration", range=[spot_min, spot_max], tickformat=",.2f")
    fig.update_yaxes(title="Amount", zeroline=True, zerolinecolor="#8994a5", zerolinewidth=1.5, rangemode="tozero", hoverformat=",.2f")
    fig.update_layout(hovermode="x unified", height=480, margin=dict(t=35, b=20, l=15, r=15), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
