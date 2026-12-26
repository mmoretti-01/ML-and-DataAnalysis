"""Compare forecast density, portfolio profit and the contribution of each price."""

import numpy as np
import streamlit as st
from plotly.subplots import make_subplots


def plot_experiment(basis, weights, distribution, cost, edge):
    first, second, third = st.columns(3)
    show_payoff = first.checkbox("Show gross payoff", value=True)
    show_hats = second.checkbox("Show individual weighted hats")
    show_calls = third.checkbox("Show call quantities", value=True)

    # Plot the central 99% of the forecast and include every strike exactly.
    quantiles = distribution.ppf(np.linspace(0.005, 0.995, 501))
    grid = np.linspace(min(quantiles[0], basis.minimum_strike), max(quantiles[-1], basis.maximum_strike), 600)
    prices = np.unique(np.r_[grid, quantiles, basis.strikes])
    density = distribution.pdf(prices)
    payoff = basis.payoff(prices, weights)
    pnl = payoff - cost
    weighted = density * pnl

    titles = ["Forecast density", "P&L (blue) and payoff (dashed)" if show_payoff else "Profit at expiration", "Probability-weighted P&L", "Expected profit per unit hat"]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.085, subplot_titles=titles)
    fig.add_scatter(x=prices, y=density, name="Density", mode="lines", fill="tozeroy", line_color="#0d9488", row=1, col=1)
    if show_hats:
        for centre, weight in zip(basis.centres, weights):
            if weight:
                fig.add_scatter(x=prices, y=weight * basis.hat(prices, centre), name=f"Hat at {centre:,.2f}", mode="lines", line_width=1, row=2, col=1)
    if show_payoff:
        fig.add_scatter(x=prices, y=payoff, name="Gross payoff", mode="lines", line=dict(color="#d69a33", dash="dash"), row=2, col=1)
    fig.add_scatter(x=prices, y=pnl, name="P&L", mode="lines", line=dict(color="#3284ef", width=3), row=2, col=1)
    if show_calls:
        quantities = basis.B @ weights
        active = abs(quantities) > 1e-12
        calls = quantities[active]
        strikes = basis.strikes[active]
        heights = basis.payoff(strikes, weights)
        markers = dict(size=10, symbol=np.where(calls > 0, "triangle-up", "triangle-down"),
                       color=np.where(calls > 0, "#0d9488", "#e05d47"))
        fig.add_scatter(x=strikes, y=heights if show_payoff else heights - cost, customdata=calls,
                        mode="markers+text" if len(calls) <= 8 else "markers", marker=markers,
                        text=[f"{q:+.4g}" for q in calls], textposition="top center", cliponaxis=False,
                        hovertemplate="Calls %{customdata:+.5f} at %{x:,.2f}<extra></extra>", row=2, col=1)
        st.caption("▲ Buy calls · ▼ Sell calls. Hover over a marker for the signed quantity at that strike.")
    for values, colour in [(np.maximum(weighted, 0), "#0d9488"), (np.minimum(weighted, 0), "#e05d47")]:
        fig.add_scatter(x=prices, y=values, mode="lines", line_color=colour, fill="tozeroy", hoverinfo="skip", row=3, col=1)
    fig.add_scatter(x=prices, y=weighted, name="Weighted P&L", mode="lines", line_width=0, row=3, col=1)

    edge = np.where(abs(edge) < 1e-12, 0, edge)
    fig.add_bar(x=basis.centres, y=edge, name="Unit profit", width=0.75 * basis.h, marker_color=np.where(edge >= 0, "#0d9488", "#e05d47"), row=4, col=1)
    fig.update_layout(height=940, hovermode="x unified", showlegend=False, margin=dict(t=45, b=20, l=15, r=15))
    fig.update_xaxes(title_text="Underlying price at expiration", row=4, col=1)
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, width="stretch")
    st.caption("The signed area under weighted P&L gives expected profit. The chart spans at least 99% of forecast probability. Calculations include the tails.")
    st.caption("Each bar shows expected profit from buying one unit hat before applying your weights. Selling reverses its sign under these assumptions.")
