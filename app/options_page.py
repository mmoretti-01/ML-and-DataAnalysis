"""Option pricing and Black–Scholes implied volatility controls."""

import math
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import streamlit as st

from data.crypto_data_export import DATA_FILE
from ml.train_models import train_models
from options.black_scholes import call_price, implied_volatility, put_price
from options.kou.estimation import KouParameters
from options.kou.pricing import european_price
from heston_page import render_heston_options
from common import kou_controls, show_kou_boundaries, ML_FEATURES, MODELS_BY_TASK, read_archive_info, slider_with_number


def run_ml_forecast(pricing_model, target_ticker, interval, horizon_days, model_names, features, tree_max_depth, volatility_window, correlation_window, kou_window_days, test_days, validation_folds, final_test_days, forecast_config):
    interval_minutes = int(interval[:-1]) * {"m": 1, "h": 60, "d": 1440}[interval[-1]]
    bars_per_day = 1440 // interval_minutes
    horizon = horizon_days * bars_per_day
    task = "volatility" if pricing_model == "Black–Scholes" else "kou_parameters"
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        results = train_models(
            target_ticker=target_ticker,
            related_tickers=tuple(ticker.removeprefix("correlation_").upper() for ticker in features if ticker.startswith("correlation_")),
            volatility_window=volatility_window,
            correlation_window=correlation_window,
            horizon=horizon,
            interval=interval,
            task=task,
            model_names=model_names,
            tree_max_depth=tree_max_depth,
            har_windows_days=(),
            features=features,
            data_file=DATA_FILE,
            test_days=test_days,
            validation_folds=validation_folds,
            final_test_days=final_test_days,
            kou_estimation_window=kou_window_days * bars_per_day if task == "kou_parameters" else None,
            kou_estimate_step=bars_per_day if task == "kou_parameters" else None,
            kou_sample_bars=forecast_config["kou_sample_bars"],
        )
    forecast = {"target_ticker": target_ticker, "horizon_days": results["final_test"]["horizon_days"], "config": forecast_config, **results["final_test"]["last_forecast"]}
    if task == "kou_parameters":
        forecast["latest"] = results["latest_forecast"]
        forecast["boundary_counts"] = results["kou_boundary_counts"]
        forecast["window_count"] = results["kou_window_count"]
    st.session_state.pop("last_holdout_kou" if task == "volatility" else "last_holdout_volatility", None)
    st.session_state["last_holdout_volatility" if task == "volatility" else "last_holdout_kou"] = forecast
    return forecast


def render_options_page():
    st.subheader("Options")
    calculation = st.sidebar.radio("Calculation", ("Model value", "Implied volatility"))
    option_type = st.sidebar.selectbox("Option type", ("call", "put"))

    if calculation == "Implied volatility":
        st.caption("Infer the Black–Scholes volatility that reproduces a market option quote.")
        spot_price = st.sidebar.number_input("Underlying price", min_value=0.01, value=100.0)
        strike_price = st.sidebar.number_input("Strike price", min_value=0.01, value=100.0)
        time_to_expiry_days = st.sidebar.number_input("Days to expiry", min_value=1, value=30)
        risk_free_rate = st.sidebar.number_input("Risk-free rate (%)", min_value=0.0, value=4.0, step=0.1) / 100
        market_option_price = st.sidebar.number_input("Market option price", min_value=0.01, value=3.50, step=0.05)
        implied_vol = implied_volatility(market_option_price, spot_price, strike_price, time_to_expiry_days / 365, risk_free_rate, option_type)
        st.metric(f"Black–Scholes implied volatility · {option_type}", f"{implied_vol:.2%}")
        st.caption("This calculation uses the market quote and Black–Scholes; it does not use an ML forecast.")
        return

    pricing_model = st.sidebar.selectbox("Pricing model", ("Black–Scholes", "Kou", "Heston"))
    if pricing_model == "Heston":
        return render_heston_options(option_type)
    parameter_source = st.sidebar.radio("Parameter source", ("Manual inputs", "ML forecast"))
    forecast = None
    origin = None

    if parameter_source == "ML forecast":
        if not DATA_FILE.exists():
            st.sidebar.info("Save a crypto archive on the Archive page before running an ML forecast.")
            return
        archive = read_archive_info(DATA_FILE)
        if not archive["interval"]:
            st.sidebar.info("Update the crypto archive from the Archive page so its bar interval is known.")
            return
        tickers = archive["tickers"]
        default_ticker = "BTCUSDT" if "BTCUSDT" in tickers else tickers[0]
        target_ticker = st.sidebar.selectbox("Forecast ticker", tickers, index=tickers.index(default_ticker))
        interval = archive["interval"]
        interval_minutes = int(interval[:-1]) * {"m": 1, "h": 60, "d": 1440}[interval[-1]]
        bars_per_day = 1440 // interval_minutes
        horizon_max = max(1, min(30, archive["days"] // 3)) if pricing_model == "Kou" else 7
        horizon_days = st.sidebar.number_input("Forecast horizon and option expiry (days)", min_value=1, max_value=horizon_max, value=1)
        task = "volatility" if pricing_model == "Black–Scholes" else "kou_parameters"
        model_options = dict(MODELS_BY_TASK[task])
        model_labels = st.sidebar.multiselect("Forecast models", tuple(model_options), default=("Decision tree",))
        model_names = tuple(model_options[label] for label in model_labels)
        tree_max_depth = st.sidebar.number_input("Tree max depth", min_value=1, max_value=10, value=3) if "decision_tree" in model_names or "random_forest" in model_names else 3
        volatility_window = 30
        correlation_window = 30
        kou_window_days = 30
        kou_sample_bars = 1
        if pricing_model == "Black–Scholes":
            features_available = (*ML_FEATURES, *(f"correlation_{ticker.lower()}" for ticker in tickers if ticker != target_ticker))
            features = st.sidebar.multiselect("Volatility input features", features_available, default=("simple_return", "rolling_volatility"))
            volatility_window = st.sidebar.number_input("Volatility feature window (bars)", min_value=2, max_value=500, value=30)
            correlation_window = st.sidebar.number_input("Correlation feature window (bars)", min_value=2, max_value=500, value=30)
        else:
            features = ()
            kou_window_days = st.sidebar.number_input("Kou input history (days)", min_value=7, max_value=max(7, min(90, archive["days"] - 2)), value=min(30, max(7, archive["days"] - 2)))
            with st.sidebar:
                kou_sample_bars = kou_controls(interval_minutes, kou_window_days, horizon_days)
        minimum_training_days = kou_window_days + horizon_days + 7 if pricing_model == "Kou" else 14
        minimum_block_days = horizon_days + 1
        default_block_days = max(7, horizon_days + 7)
        with st.sidebar.expander("Walk-forward evaluation", expanded=True):
            maximum_test_days = max(minimum_block_days, min(90, archive["days"] - minimum_training_days - minimum_block_days))
            test_days = slider_with_number("Validation period (days)", minimum_block_days, maximum_test_days, min(default_block_days, maximum_test_days), "options_validation_test_days")
            maximum_final_test_days = max(minimum_block_days, min(90, archive["days"] - minimum_training_days - test_days))
            final_test_days = slider_with_number("Final test period (days)", minimum_block_days, maximum_final_test_days, min(default_block_days, maximum_final_test_days), "options_final_test_days")
            maximum_validation_folds = (archive["days"] - minimum_training_days - final_test_days) // test_days
            validation_folds = slider_with_number("Validation folds", 1, max(1, min(10, maximum_validation_folds)), min(2, max(1, maximum_validation_folds)), "options_validation_folds")
        has_enough_history = maximum_validation_folds >= 1
        st.sidebar.caption(f"Each validation fold tests {test_days} days; the final holdout tests {final_test_days} days. Training expands before each test period.")
        if not has_enough_history:
            st.sidebar.warning("This archive is too short for the selected estimation window and horizon. Shorten them or fetch more history.")
        forecast_config = {"pricing_model": pricing_model, "target_ticker": target_ticker, "interval": interval, "horizon_days": horizon_days, "models": model_names, "features": tuple(features), "tree_depth": tree_max_depth, "volatility_window": volatility_window, "correlation_window": correlation_window, "kou_window_days": kou_window_days, "kou_sample_bars": kou_sample_bars, "test_days": test_days, "validation_folds": validation_folds, "final_test_days": final_test_days, "archive_end": archive["end"], "archive_rows": archive["rows"]}
        if st.sidebar.button("Run forecast", type="primary", disabled=not model_names or (pricing_model == "Black–Scholes" and not features) or not has_enough_history):
            try:
                with st.spinner("Fitting and evaluating the ML forecast…"):
                    forecast = run_ml_forecast(pricing_model, target_ticker, interval, horizon_days, model_names, features, tree_max_depth, volatility_window, correlation_window, kou_window_days, test_days, validation_folds, final_test_days, forecast_config)
            except Exception as error:
                st.sidebar.error(f"The ML forecast could not be completed: {error}")
                return
        forecast_key = "last_holdout_volatility" if pricing_model == "Black–Scholes" else "last_holdout_kou"
        forecast = forecast or st.session_state.get(forecast_key)
        if not forecast or forecast.get("config") != forecast_config:
            st.info("Run the forecast above to create a holdout forecast for this ticker and expiry.")
            return
        if pricing_model == "Kou":
            origin = st.sidebar.radio("Pricing date", ("Historical holdout", "Latest saved price"))
            show_kou_boundaries(forecast["boundary_counts"], forecast["window_count"])
            if origin == "Latest saved price":
                forecast = {**forecast, **forecast["latest"]}
        model_name = st.sidebar.selectbox("Use forecast from", tuple(forecast["predictions"] if pricing_model == "Black–Scholes" else forecast["predicted_parameters"]))
        spot_price = float(forecast["spot_price"])
        time_to_expiry_days = float(forecast["horizon_days"])
        st.sidebar.metric("Underlying at forecast origin", f"{spot_price:.4f}")
        st.sidebar.caption(f"Forecast origin: {forecast['timestamp']:%Y-%m-%d %H:%M} UTC · expiry: {forecast['target_end']:%Y-%m-%d %H:%M} UTC")
    else:
        spot_price = st.sidebar.number_input("Underlying price", min_value=0.01, value=100.0)
        time_to_expiry_days = st.sidebar.number_input("Days to expiry", min_value=1, value=30)
        model_name = "Manual"

    strike_price = st.sidebar.number_input("Strike price", min_value=0.01, value=spot_price)
    risk_free_rate = st.sidebar.number_input("Risk-free rate (%)", min_value=0.0, value=4.0, step=0.1) / 100
    market_option_price = st.sidebar.number_input("Market option quote (optional; 0 skips comparison)", min_value=0.0, value=0.0, step=0.05)
    time_to_expiry = time_to_expiry_days / 365

    if pricing_model == "Black–Scholes":
        if parameter_source == "Manual inputs":
            annual_volatility = st.sidebar.number_input("Annual volatility (%)", min_value=0.1, value=25.0, step=0.1) / 100
        else:
            period_volatility = max(0.0001, float(forecast["predictions"][model_name]))
            annual_volatility = period_volatility * math.sqrt(365 / time_to_expiry_days)
            st.sidebar.metric("Predicted period volatility", f"{period_volatility:.4%}")
            st.sidebar.metric("Annualized Black–Scholes volatility", f"{annual_volatility:.2%}")
        price_function = call_price if option_type == "call" else put_price
        model_price = price_function(spot_price, strike_price, time_to_expiry, risk_free_rate, annual_volatility)
    elif parameter_source == "ML forecast":
        predicted = forecast["predicted_parameters"][model_name]
        parameters = KouParameters(
            annual_drift=0.0,
            annual_diffusion_volatility=predicted["future_annual_diffusion_volatility"],
            annual_jump_intensity=predicted["future_annual_jump_intensity"],
            upward_jump_probability=predicted["future_upward_jump_probability"],
            upward_jump_rate=predicted["future_upward_jump_rate"],
            downward_jump_rate=predicted["future_downward_jump_rate"],
        )
        model_price = european_price(spot_price, strike_price, time_to_expiry, risk_free_rate, parameters, option_type)
        if parameters.annual_jump_intensity > 5000 and not math.isclose(parameters.annual_jump_intensity, 5000):
            st.warning("The forecast exceeds the 5,000/year fitting limit. Regression can extrapolate beyond the fitted values.")
        st.sidebar.caption(f"Predicted annual jump rate: {parameters.annual_jump_intensity:.4g}; positive-jump probability: {parameters.upward_jump_probability:.3f}.")
    else:
        parameters = KouParameters(
            annual_drift=0.0,
            annual_diffusion_volatility=st.sidebar.number_input("Diffusion volatility (%)", min_value=0.1, value=25.0, step=0.1) / 100,
            annual_jump_intensity=st.sidebar.number_input("Jump intensity (per year)", min_value=0.001, value=2.0, step=0.1),
            upward_jump_probability=st.sidebar.number_input("Upward jump probability (%)", min_value=0.1, max_value=99.9, value=50.0, step=0.1) / 100,
            upward_jump_rate=st.sidebar.number_input("Upward jump rate (must be above 1)", min_value=1.0001, value=10.0, step=0.1),
            downward_jump_rate=st.sidebar.number_input("Downward jump rate", min_value=0.0001, value=10.0, step=0.1),
        )
        model_price = european_price(spot_price, strike_price, time_to_expiry, risk_free_rate, parameters, option_type)

    st.subheader(f"{pricing_model} model value")
    st.metric(f"{option_type.title()} model value", f"{model_price:.4f}")
    if pricing_model == "Kou":
        st.caption("Calculated deterministically with Kou’s European pricing formula; Fourier integration is used for extreme jump settings. No Monte Carlo sampling is used.")
        if parameter_source == "ML forecast":
            st.caption("This experiment uses the predicted rolling estimate at expiry for the entire option lifetime. It assumes historical jump parameters also apply under risk-neutral pricing.")
    if market_option_price > 0:
        st.metric("Model value minus market quote", f"{model_price - market_option_price:+.4f}")
    else:
        st.caption("Enter a market option quote to compare it with this model value. Quotes are not fetched by the app.")
    if pricing_model == "Kou" and parameter_source == "ML forecast" and origin == "Latest saved price":
        st.caption("The model uses all completed training periods. The price and expiry are based on the last saved bar, which may be stale.")
    elif parameter_source == "ML forecast":
        st.caption("This uses the selected model’s final-holdout forecast. Enter a historical option quote from that forecast origin for a retrospective comparison.")
