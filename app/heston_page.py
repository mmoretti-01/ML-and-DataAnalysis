"""Shared Heston history controls, variance forecasts and European option prices."""

import numpy as np
import pandas as pd
import streamlit as st

from data.time_utils import interval_to_minutes
from common import read_archive_info
from data.providers.binance import DATA_FILE
from ml.tasks.heston import compare_heston_forecasts, forecast_heston_parameters
from options.heston.forecast import backtest_heston
from options.heston.parameters import HestonParameters
from options.heston.pricing import european_price


def heston_history(ticker, archive, parameter_targets=False):
    interval = archive["interval"]
    if not interval:
        raise ValueError("Update the crypto archive to save its candle interval.")
    minutes = interval_to_minutes(interval)
    hours = [h for h in (1, 2, 3, 4, 6, 8, 12, 24) if 60 * h >= 2 * minutes and 60 * h % minutes == 0]
    if not hours or archive["days"] < 4:
        raise ValueError("Save at least four days of intraday crypto candles first.")
    mode = st.sidebar.radio("Heston estimation", ("Rolling", "Expanding")).lower()
    block = st.sidebar.selectbox("Variance block (hours)", hours)
    lag_choices = [hours for hours in (24, 48, 72, 96, 168) if hours >= 3 * block]
    max_lag = st.sidebar.selectbox("Maximum autocorrelation lag (hours)", lag_choices, index=lag_choices.index(72))
    horizon = st.sidebar.number_input("Forecast horizon (days)", 1, min(30, archive["days"] - 3), 1)
    label = "Rolling window (days)" if mode == "rolling" else "Minimum history (days)"
    maximum = archive["days"] - horizon
    window = st.sidebar.number_input(label, 3, maximum, min(90, maximum))
    st.sidebar.caption("Each day we estimate four parameters together. Initial variance uses only the last complete block.")
    with np.load(DATA_FILE, allow_pickle=False) as saved:
        index = saved["tickers"].astype(str).tolist().index(ticker)
        close = saved["information"].astype(str).tolist().index("Close")
        prices = pd.Series(saved["data"][index, close], index=pd.to_datetime(saved["timestamps"], utc=True))
    estimates = backtest_heston(prices, minutes, window, horizon, block, mode, parameter_targets=parameter_targets, max_lag_hours=max_lag)
    missing = estimates.initial_variance.isna().sum()
    if missing:
        st.warning(f"Skipped {missing} daily fits with unreliable or undefined estimates. Try a different variance block or window.")
    return estimates, horizon, block, prices


def show_decay_curve(row, block):
    hours = np.arange(1, len(row.autocorrelations) + 1) * block
    fitted = row.decay_amplitude * np.exp(-row.mean_reversion_speed * hours / (365 * 24))
    chart = pd.DataFrame({"Lag (hours)": hours, "Observed": row.autocorrelations, "Fitted decay": fitted})
    st.subheader("Historical variance autocorrelation")
    st.caption(f"{len(hours)} lags through {hours[-1]} hours · Amplitude {row.decay_amplitude:.3f} · Fit RMSE {row.decay_rmse:.4f}")
    st.line_chart(chart, x="Lag (hours)", y=["Observed", "Fitted decay"], y_label="Autocorrelation")
    st.caption("Zero lag is excluded. Lag length is limited to half the available history. RMSE measures curve fit, not forecast accuracy.")
    if row.half_life_days * 24 > hours[-1]:
        st.warning("The fitted half-life exceeds the measured lag range. Try a longer maximum lag.")


def show_estimate(row, block, pricing_inputs=None):
    columns = st.columns(3)
    columns[0].metric("History used", f"{row.history_days:.0f} days")
    columns[1].metric("Variance half-life", f"{row.half_life_days * 24:.2f} hours")
    columns[2].metric("Half-lives in history", f"{row.observed_half_lives:.2f}")
    if row.observed_half_lives < 1:
        st.warning("The history covers less than one estimated half-life. Mean reversion may be poorly identified.")
    if row.half_life_days * 24 < 2 * block:
        st.warning("The estimated half-life spans fewer than two variance blocks. Measurement noise may inflate mean reversion.")
    table = row[list(HestonParameters.__annotations__)].rename("Historical estimate").to_frame()
    if pricing_inputs is not None:
        table["Used for pricing"] = pd.Series(vars(pricing_inputs))
    st.dataframe(table, width="stretch")
    st.caption("Half-life warnings are heuristics. Block variance and return–shock correlation are noisy proxies for instantaneous variance and ρ.")
    show_decay_curve(row, block)


def show_parameter_forecasts(actual, forecasts, horizon):
    st.subheader(f"Heston estimates {horizon} day(s) ahead")
    errors = {name: (values - actual).abs().mean() for name, values in forecasts.items()}
    st.caption("Mean absolute errors against the later fit. Persistence repeats the estimate at each forecast date.")
    st.dataframe(pd.DataFrame(errors), width="stretch")
    parameter = st.selectbox("Parameter to plot", actual.columns)
    chart = pd.DataFrame({name: values[parameter] for name, values in forecasts.items()})
    chart["Later estimate"] = actual[parameter]
    st.line_chart(chart)
    last = actual.index[-1]
    expiry = last + pd.Timedelta(days=horizon)
    st.caption(f"Last forecast on {last:%Y-%m-%d} for {expiry:%Y-%m-%d}. Initial variance here means the last block at that later date.")
    table = pd.DataFrame({name: values.iloc[-1] for name, values in forecasts.items()})
    table["Later estimate"] = actual.iloc[-1]
    st.dataframe(table, width="stretch")
    st.caption("Models train once on completed outcomes before testing. Overlapping windows can make persistence strong. Options can use the four structural forecasts with the current variance.")


def render_heston_forecasts(ticker, archive):
    try:
        target = st.sidebar.radio("Heston target", ("Accumulated variance", "Parameter estimates"))
        parameters = target == "Parameter estimates"
        estimates, horizon, block, _ = heston_history(ticker, archive, parameter_targets=parameters)
        test_days = st.sidebar.number_input("Test period (daily origins)", 1, len(estimates), min(30, len(estimates)))
        models = st.sidebar.multiselect("Parameter models" if parameters else "Additional variance forecasts", ("linear_regression", "decision_tree", "random_forest"), default=("decision_tree",) if parameters else ())
        depth = st.sidebar.number_input("Tree max depth", 1, 10, 3) if any(name != "linear_regression" for name in models) else 3
        if parameters:
            actual, predictions = forecast_heston_parameters(estimates, horizon, test_days, models, depth)
            show_parameter_forecasts(actual, predictions, horizon)
            return show_estimate(estimates.loc[actual.index[-1]], block)
        forecasts = compare_heston_forecasts(estimates, horizon, test_days, models, depth)
    except ValueError as error:
        st.warning(str(error))
        return
    st.subheader(f"{ticker} · {horizon}-day accumulated variance")
    st.caption("Dates on the chart are forecast origins. Errors are in squared log-return units.")
    st.caption("Each day, Heston forecasts integrated variance. Persistence holds the last block’s variance rate constant. Realized variance sums subsequent squared log returns.")
    errors = forecasts.drop(columns="realized").sub(forecasts.realized, axis=0).abs().mean()
    st.dataframe(errors.rename("Mean absolute error").to_frame().style.format("{:.7f}"), width="stretch")
    st.line_chart(forecasts)
    st.caption(f"{len(forecasts)} forecast dates. Multi-day outcomes overlap. Optional regressors train once on outcomes known by the first scheduled test date.")
    if (forecasts < 0).any().any():
        st.warning("A regression predicted negative variance. The unadjusted prediction is included in its error.")
    last = forecasts.index[-1]
    st.subheader(f"Last valid estimate · {last:%Y-%m-%d %H:%M} UTC")
    show_estimate(estimates.loc[last], block)
    with st.expander("Daily parameter estimates and forecasts"):
        st.dataframe(estimates.drop(columns="autocorrelations"), width="stretch")
        st.dataframe(forecasts, width="stretch")


def render_heston_options(option_type):
    source = st.sidebar.radio("Parameter source", ("Historical estimates", "ML forecast", "Manual inputs"))
    try:
        if source != "Manual inputs":
            if not DATA_FILE.exists():
                st.info("Save a crypto archive first.")
                return
            archive = read_archive_info(DATA_FILE)
            ticker = st.sidebar.selectbox("Underlying", archive["tickers"])
            estimates, days, block, prices = heston_history(ticker, archive, parameter_targets=source == "ML forecast")
            valid = estimates.dropna(subset=["initial_variance"])
            if source == "ML forecast":
                model = st.sidebar.selectbox("Forecast model", ("decision_tree", "linear_regression", "random_forest"), format_func=lambda name: name.replace("_", " ").title())
                depth = st.sidebar.number_input("Tree max depth", 1, 10, 3) if model != "linear_regression" else 3
                test_days = st.sidebar.number_input("Test period (daily origins)", 1, len(estimates), min(30, len(estimates)))
                _, predictions = forecast_heston_parameters(estimates, days, test_days, [model], depth)
                valid = estimates.loc[predictions[model].index]
                st.sidebar.caption("Choose a historical test date. The model trains once on outcomes known by the start of the test period.")
            date = st.sidebar.selectbox("Pricing date (UTC)", valid.index[::-1], format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"))
            row = valid.loc[date]
            spot = float(prices.at[date])
            historical = HestonParameters(**row[list(HestonParameters.__annotations__)].to_dict())
            parameters = historical
            if source == "ML forecast":
                inputs = predictions[model].loc[date].copy()
                inputs["initial_variance"] = historical.initial_variance
                parameters = HestonParameters(**inputs.to_dict())
                st.caption("Variance comes from the pricing date. The four structural estimates forecast for expiry are held constant over the option lifetime.")
            st.sidebar.metric("Spot at forecast date", f"{spot:.2f}")
            st.caption(f"Expiry {(date + pd.Timedelta(days=days)):%Y-%m-%d %H:%M} UTC. Historical estimates assume zero variance risk premium.")
        else:
            spot = st.sidebar.number_input("Underlying price", min_value=0.01, value=100.0)
            days = st.sidebar.number_input("Days to expiry", min_value=1, value=30)
            parameters = HestonParameters(
                initial_variance=st.sidebar.number_input("Initial variance", min_value=0.0, value=0.04),
                mean_reversion_speed=st.sidebar.number_input("Mean reversion per year", min_value=0.001, value=2.0),
                long_run_variance=st.sidebar.number_input("Long-run variance", min_value=0.0001, value=0.04, format="%.4f"),
                volatility_of_variance=st.sidebar.number_input("Volatility of variance", min_value=0.0, value=0.3),
                price_variance_correlation=st.sidebar.number_input("Correlation", -1.0, 1.0, -0.7),
            )
        strike = st.sidebar.number_input("Strike price", min_value=0.01, value=spot)
        rate = st.sidebar.number_input("Risk-free rate (%)", value=4.0, step=0.1) / 100
        quote = st.sidebar.number_input("Historical or manual quote (optional)", min_value=0.0, value=0.0)
        price = european_price(spot, strike, days / 365, rate, parameters, option_type)
        st.metric(f"Heston {option_type} model value", f"{price:.4f}")
        if quote:
            st.metric("Model value minus quote", f"{price - quote:+.4f}")
        if source == "ML forecast":
            baseline = european_price(spot, strike, days / 365, rate, historical, option_type)
            st.metric("Historical Heston value", f"{baseline:.4f}")
            st.caption(f"ML minus historical value {price - baseline:+.4f}. Half-life diagnostics below use the historical fit.")
        if source != "Manual inputs":
            show_estimate(row, block, parameters if source == "ML forecast" else None)
    except (ValueError, ArithmeticError) as error:
        st.warning(str(error))
