"""Black–Scholes inputs and results."""

import math

import streamlit as st

from options.black_scholes import call_price, implied_volatility, put_price


def render_options_page():
    st.subheader("Black–Scholes option pricing")
    st.caption("Price a European option with manually entered volatility or the last ML holdout forecast.")
    forecast = st.session_state.get("last_holdout_volatility")
    volatility_sources = ("Manual volatility", "Final holdout ML forecast") if forecast else ("Manual volatility",)
    volatility_source = st.sidebar.selectbox("Volatility source", volatility_sources)
    option_type = st.sidebar.selectbox("Option type", ("call", "put"))
    if volatility_source == "Final holdout ML forecast":
        model_name = st.sidebar.selectbox("Forecast model", tuple(forecast["predictions"]))
        period_volatility = max(0.0001, float(forecast["predictions"][model_name]))
        time_to_expiry_days = forecast["horizon_days"]
        assumed_volatility = period_volatility * math.sqrt(365 / time_to_expiry_days)
        spot_price = float(forecast["spot_price"])
        st.sidebar.metric("Predicted period volatility", f"{period_volatility:.4%}")
        st.sidebar.metric("Realized holdout volatility", f"{forecast['actual_volatility']:.4%}")
        st.sidebar.metric("Annualized Black–Scholes volatility", f"{assumed_volatility:.2%}")
        st.sidebar.caption(f"Using {forecast['target_ticker']} spot from {forecast['timestamp']:%Y-%m-%d %H:%M} UTC; expiry matches the {time_to_expiry_days:g}-day forecast.")
    else:
        spot_price = st.sidebar.number_input("Underlying price", min_value=0.01, value=100.0)
        time_to_expiry_days = st.sidebar.number_input("Days to expiry", min_value=1, value=30)
        assumed_volatility = st.sidebar.number_input("Assumed volatility (%)", min_value=0.1, value=25.0, step=0.1) / 100
    strike_price = st.sidebar.number_input("Strike price", min_value=0.01, value=100.0)
    risk_free_rate = st.sidebar.number_input("Risk-free rate (%)", min_value=0.0, value=4.0, step=0.1) / 100
    market_option_price = st.sidebar.number_input("Market option price", min_value=0.01, value=3.50, step=0.05)
    time_to_expiry = time_to_expiry_days / 365
    price_function = call_price if option_type == "call" else put_price
    theoretical_price = price_function(spot_price, strike_price, time_to_expiry, risk_free_rate, assumed_volatility)
    implied_vol = implied_volatility(market_option_price, spot_price, strike_price, time_to_expiry, risk_free_rate, option_type)
    price_column, volatility_column = st.columns(2)
    price_column.metric(f"Theoretical {option_type} price", f"{theoretical_price:.4f}")
    volatility_column.metric("Implied volatility from market price", f"{implied_vol:.2%}")
    if volatility_source == "Final holdout ML forecast":
        st.caption("Enter the historical option quote from the forecast origin to compare it with this theoretical price. Option quotes are not fetched by the app.")
    else:
        st.caption("Underlying, strike, expiry, rates, volatility, and option quote are entered manually.")
