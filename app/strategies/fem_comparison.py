"""Compare the forecast, its difference from market pricing and the optimal payoff."""

import numpy as np
import streamlit as st
from plotly.subplots import make_subplots
from scipy.integrate import trapezoid
from scipy.sparse.linalg import spsolve


def plot_comparison(basis, weights, mode, forecast, market, edge):
    # Include the central 99% of both distributions, even for narrow forecasts.
    probabilities = np.linspace(0.005, 0.995, 501)
    grid = np.linspace(basis.minimum_strike, basis.maximum_strike, 1001)
    prices = np.unique(np.r_[grid, basis.strikes, forecast.ppf(probabilities), market.ppf(probabilities)])
    physical = forecast.pdf(prices)
    risk_neutral = market.pdf(prices)
    difference = physical - risk_neutral

    has_edge = not np.allclose(edge, 0, atol=1e-12)
    projection = spsolve(basis.M, edge) if has_edge else np.zeros_like(edge)
    projected = basis.payoff(prices, projection)

    # Measure projection error only where the basis can represent a payoff.
    inside = (prices >= basis.minimum_strike) & (prices <= basis.maximum_strike)
    total = trapezoid(difference[inside]**2, prices[inside])
    residual = trapezoid((difference[inside] - projected[inside])**2, prices[inside])

    error, details = st.columns(2)
    error.metric("Projection error", f"{np.sqrt(residual / total):.2%}" if total > 0 else "—")
    if mode == "Manual":
        best = basis.norm(weights) * basis.norm(projection)
        details.metric("Shape efficiency", f"{weights @ edge / best:.1%}" if best > 0 else "—",
                       help="Expected profit divided by the best possible at your current payoff norm.")
    else:
        overlay = details.checkbox("Overlay my manual payoff")

    titles = ["Expiration price densities", "Physical minus risk-neutral density", "Gross payoffs at expiration"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.11, subplot_titles=titles)

    def curve(row, values, label, colour, dash="solid"):
        fig.add_scatter(x=prices, y=values, name=label, mode="lines", line=dict(color=colour, width=2.5, dash=dash), row=row, col=1)

    curve(1, physical, "Physical forecast", "#0d9488")
    curve(1, risk_neutral, "Risk-neutral market", "#e59328", "dash")
    for values, colour in [(np.maximum(difference, 0), "rgba(16,185,129,0.28)"), (np.minimum(difference, 0), "rgba(239,68,68,0.26)")]:
        fig.add_scatter(x=prices, y=values, mode="lines", line_width=0, fill="tozeroy", fillcolor=colour, hoverinfo="skip", showlegend=False, row=2, col=1)
    curve(2, difference, "Density difference", "#8194a8")
    curve(2, projected, "FEM projection", "#a478ed", "dash")
    if mode == "Manual":
        curve(3, basis.payoff(prices, weights), "Manual", "#3284ef")
    else:
        curve(3, basis.payoff(prices, weights), "L² optimal", "#e59328")
        if overlay:
            curve(3, basis.payoff(prices, st.session_state.fem_manual), "Manual", "#3284ef", "dash")
    for strike in (basis.minimum_strike, basis.maximum_strike):
        fig.add_vline(x=strike, line_dash="dot", line_width=1, line_color="#94a3b8")

    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(title_text="Underlying price at expiration", row=3, col=1)
    fig.update_layout(height=830, hovermode="x unified", legend=dict(orientation="h", y=-0.11), margin=dict(t=40, b=30, l=15, r=15))
    st.plotly_chart(fig, width="stretch")
    st.caption("Green shows where your forecast density is higher, red where it is lower. The dotted lines bound the strike grid used to estimate relative L² projection error.")
