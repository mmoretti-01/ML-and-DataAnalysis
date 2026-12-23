"""Black–Scholes inputs and results."""

import streamlit as st

from options.black_scholes import call_price, implied_volatility, put_price


def render_options_page():
    st.subheader("Black–Scholes option pricing")
    st.caption("Enter an example European option and a market price. The implied-volatility solver works backwards from that price.")
    option_type = st.sidebar.selectbox("Option type", ("call", "put"))
    spot_price = st.sidebar.number_input("Underlying price", min_value=0.01, value=100.0)
    strike_price = st.sidebar.number_input("Strike price", min_value=0.01, value=100.0)
    time_to_expiry_days = st.sidebar.number_input("Days to expiry", min_value=1, value=30)
    risk_free_rate = st.sidebar.number_input("Risk-free rate (%)", min_value=0.0, value=4.0, step=0.1) / 100
    assumed_volatility = st.sidebar.number_input("Assumed volatility (%)", min_value=0.1, value=25.0, step=0.1) / 100
    market_option_price = st.sidebar.number_input("Market option price", min_value=0.01, value=3.50, step=0.05)
    time_to_expiry = time_to_expiry_days / 365
    price_function = call_price if option_type == "call" else put_price
    theoretical_price = price_function(spot_price, strike_price, time_to_expiry, risk_free_rate, assumed_volatility)
    implied_vol = implied_volatility(market_option_price, spot_price, strike_price, time_to_expiry, risk_free_rate, option_type)
    price_column, volatility_column = st.columns(2)
    price_column.metric(f"Theoretical {option_type} price", f"{theoretical_price:.4f}")
    volatility_column.metric("Implied volatility from market price", f"{implied_vol:.2%}")
    st.caption("All values are manually entered. Market data and option-chain fetching are not connected yet.")
