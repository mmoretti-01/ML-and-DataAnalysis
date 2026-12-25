"""ML controls and walk-forward evaluation display."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import math

import streamlit as st

from data.time_utils import bars_to_days, days_to_bars, interval_to_minutes
from data.providers.binance import DATA_FILE as CRYPTO_DATA_FILE
from data.providers.yahoo import DATA_FILE as STOCK_DATA_FILE
from ml.train_models import train_models
from ml.evaluation.volatility_comparison import compare_volatility_horizons

from heston_page import render_heston_forecasts
from common import kou_controls, ML_FEATURES, MODELS_BY_TASK, render_ml_results, render_volatility_comparison, scaled_progress, slider_with_number


def render_ml_page(market, tickers, archive_info=None):
    with st.sidebar.expander("Prediction", expanded=True):
        default_index = tickers.index("NVDA") if market == "Stocks" and "NVDA" in tickers else 0
        target_ticker = st.selectbox("Target ticker", tickers, index=default_index)
        tasks = ("direction", "return", "volatility", "volatility_comparison", "kou_parameters", "heston") if market == "Crypto" else ("direction", "return", "volatility")
        labels = {"volatility_comparison": "Realized volatility comparison", "kou_parameters": "Kou parameter estimates", "heston": "Heston"}
        task = st.selectbox("Prediction target", tasks, format_func=lambda value: labels.get(value, value.title()))
    if task == "heston":
        return render_heston_forecasts(target_ticker, archive_info)
    interval = archive_info["interval"]
    interval_minutes = interval_to_minutes(interval)
    bars_per_day = days_to_bars(1, interval_minutes)
    model_task = "volatility" if task == "volatility_comparison" else task
    with st.sidebar.expander("Models and input features", expanded=True):
        model_options = dict(MODELS_BY_TASK[model_task])
        if market == "Stocks":
            model_options.pop("HAR-RV benchmark", None)
        model_labels = st.multiselect("Models", tuple(model_options), default=("Decision tree",))
        model_names = tuple(model_options[label] for label in model_labels)
        tree_max_depth = slider_with_number("Tree max depth", min_value=1, max_value=10, value=3, key="tree_max_depth")
        if task == "volatility_comparison":
            st.caption("Persistence, EWMA, GARCH, and HAR-RV are included automatically. Select the ML models to add.")
        har_windows_days = (1, 7, 30) if task == "volatility_comparison" else (st.multiselect("HAR-RV windows (calendar days)", tuple(range(1, 91)), default=(1, 7, 30)) if task == "volatility" and market == "Crypto" else ())
        if har_windows_days and task == "volatility":
            st.caption("For a standard next-day HAR-RV forecast, choose 1-hour bars and a 24-bar horizon.")
        har_input_features = tuple(f"har_rv_{days}d" for days in har_windows_days) if task in {"volatility", "volatility_comparison"} and market == "Crypto" else ()
        available_features = (*ML_FEATURES, *archive_info["candle_features"], *har_input_features, *(f"correlation_{ticker.lower()}" for ticker in tickers if ticker != target_ticker))
        default_features = ("simple_return", "rolling_volatility", *har_input_features)
        if task == "kou_parameters":
            selected_features = ()
            st.caption("The models forecast the five pricing parameters. Drift is fitted only during estimation.")
        elif task == "volatility_comparison":
            horizon_minutes = {"1h": 60, "6h": 360, "24h": 1440, "7d": 10080}
            available_horizons = {label: duration // interval_minutes for label, duration in horizon_minutes.items() if duration >= interval_minutes and duration % interval_minutes == 0}
            selected_horizon_labels = st.multiselect("Forecast horizons", tuple(available_horizons), default=tuple(available_horizons))
            horizons = {label: available_horizons[label] for label in selected_horizon_labels}
            horizon = max(horizons.values(), default=1)
            horizon_days = max(1, math.ceil(bars_to_days(horizon, interval_minutes)))
            selected_features = st.multiselect("Input features", available_features, default=default_features)
        else:
            selected_features = st.multiselect("Input features", available_features, default=default_features)
        if har_input_features:
            st.caption("Selected HAR-RV windows are available as trailing input features; the HAR-RV benchmark is evaluated separately.")
    with st.sidebar.expander("Data range", expanded=True):
        days = archive_info["days"]
        st.caption(f"Using saved archive: {archive_info['start'][:10]} to {archive_info['end'][:10]} · {len(tickers)} ticker(s) · change it on the Archive page.")
        kou_sample_bars = 1
        if task == "kou_parameters":
            maximum_kou_window_days = max(7, min(90, days - 2))
            kou_window_days = slider_with_number("Kou input history (days)", min_value=7, max_value=maximum_kou_window_days, value=min(30, maximum_kou_window_days), key="kou_estimation_window_days")
            horizon_days = slider_with_number("Parameter forecast horizon (days)", min_value=1, max_value=max(1, min(30, days // 3)), value=1, key="kou_horizon_days")
            horizon = horizon_days * bars_per_day
            kou_step_days = 1
            kou_sample_bars = kou_controls(interval_minutes, kou_window_days, horizon_days)
        else:
            if task == "volatility_comparison":
                maximum_horizon = 7 * bars_per_day
            else:
                maximum_horizon = 7 * bars_per_day if task == "volatility" else 1440
                horizon = slider_with_number("Prediction horizon (bars)", min_value=1, max_value=maximum_horizon, value=min(60, maximum_horizon), key="prediction_horizon")
                horizon_days = max(1, math.ceil(horizon / bars_per_day))
        if task in {"volatility", "volatility_comparison"}:
            st.caption(f"Maximum: 7 days ({maximum_horizon:,} bars at {interval}). Current horizon: about {horizon / bars_per_day:.2f} days.")
        minimum_block_days = horizon_days + 1 if task in {"volatility", "volatility_comparison", "kou_parameters"} else 1
        default_block_days = max(7, horizon_days + 7) if task in {"volatility", "volatility_comparison", "kou_parameters"} else (1 if market == "Stocks" else 7)
        minimum_train_days = kou_window_days + horizon_days + 7 if task == "kou_parameters" else (3 if market == "Stocks" else 14)
        minimum_train_days += max(har_windows_days, default=1) if har_windows_days else 0
        if market == "Stocks":
            st.caption(f"Walk-forward setup needs about {minimum_train_days + 2 * default_block_days + 14} history days for its current defaults.")
    volatility_window = 30
    if task != "kou_parameters":
        with st.sidebar.expander("Feature window", expanded=True):
            volatility_window = slider_with_number("Shared lookback (bars)", min_value=2, max_value=500, value=30, key="volatility_window")
            st.caption("Rolling features use completed candles. Relative features compare the latest candle with the previous window.")
    correlation_window = volatility_window
    with st.sidebar.expander("Walk-forward evaluation", expanded=True):
        maximum_test_days = max(minimum_block_days, min(90, days - minimum_train_days - minimum_block_days))
        test_days = slider_with_number("Test period (days)", min_value=minimum_block_days, max_value=maximum_test_days, value=min(default_block_days, maximum_test_days), key="validation_test_days")
        maximum_final_test_days = max(minimum_block_days, min(90, days - minimum_train_days - test_days))
        final_test_days = slider_with_number("Final test period (days)", min_value=minimum_block_days, max_value=maximum_final_test_days, value=min(max(default_block_days, test_days), maximum_final_test_days), key="final_test_days")
        maximum_validation_folds = (days - minimum_train_days - final_test_days) // test_days
        validation_folds = slider_with_number("Validation folds", min_value=1, max_value=max(1, min(10, maximum_validation_folds)), value=min(1 if market == "Stocks" else 2, max(1, maximum_validation_folds)), key="validation_folds")
        has_enough_history = maximum_validation_folds >= 1
        if not has_enough_history:
            st.warning(f"Choose shorter test periods or fetch more data; this setup needs at least {minimum_train_days} training days plus one validation and one final test period.")

    comparison_signature = (target_ticker, interval, tuple(horizons.items()), model_names, tree_max_depth, tuple(selected_features), volatility_window, correlation_window, test_days, validation_folds, final_test_days) if task == "volatility_comparison" else None
    if st.button("Run ML analysis", type="primary", disabled=(not selected_features and task != "kou_parameters") or not model_names or not has_enough_history or (task == "volatility_comparison" and not horizons)):
        st.session_state.pop("last_holdout_volatility", None)
        related_tickers = () if task == "kou_parameters" else tuple(
            ticker for ticker in tickers
            if ticker != target_ticker and f"correlation_{ticker.lower()}" in selected_features
        )
        data_file = STOCK_DATA_FILE if market == "Stocks" else CRYPTO_DATA_FILE
        log = StringIO()
        progress_bar = st.progress(0, text="Starting ML analysis…")
        status = st.empty()
        report_model_progress = scaled_progress(progress_bar, status, 0.02, 0.99)
        try:
            with st.spinner("Running the model on saved market data…"), redirect_stdout(log), redirect_stderr(log):
                settings = {"target_ticker": target_ticker, "related_tickers": related_tickers, "volatility_window": volatility_window, "correlation_window": correlation_window, "interval": interval, "model_names": model_names, "tree_max_depth": tree_max_depth, "features": selected_features, "data_file": data_file, "test_days": test_days, "validation_folds": validation_folds, "final_test_days": final_test_days}
                if task == "volatility_comparison":
                    results = compare_volatility_horizons(horizons, progress_callback=report_model_progress, **settings)
                else:
                    results = train_models(horizon=horizon, task=task, har_windows_days=har_windows_days, kou_estimation_window=kou_window_days * bars_per_day if task == "kou_parameters" else None, kou_estimate_step=kou_step_days * bars_per_day if task == "kou_parameters" else None, kou_sample_bars=kou_sample_bars, progress_callback=report_model_progress, **settings)
            st.success("ML analysis complete")
            scaled_progress(progress_bar, status, 0, 1)(1, "Complete")
            if task == "volatility_comparison":
                st.session_state.pop("last_holdout_volatility", None)
                st.session_state.pop("last_holdout_kou", None)
                st.session_state["volatility_comparison_results"] = results
                st.session_state["volatility_comparison_signature"] = comparison_signature
            elif task == "volatility":
                st.session_state.pop("last_holdout_kou", None)
                st.session_state["last_holdout_volatility"] = {
                    "target_ticker": target_ticker,
                    **results["final_test"]["last_forecast"],
                }
            elif task == "kou_parameters":
                st.session_state.pop("last_holdout_volatility", None)
                st.session_state["last_holdout_kou"] = {
                    "target_ticker": target_ticker,
                    "horizon_days": results["final_test"]["horizon_days"],
                    **results["final_test"]["last_forecast"],
                }
            else:
                st.session_state.pop("last_holdout_volatility", None)
                st.session_state.pop("last_holdout_kou", None)
            if task != "volatility_comparison":
                render_ml_results(results)
        except Exception as error:
            st.error(f"The ML analysis could not be completed: {error}")
        output = log.getvalue().strip()
        if output:
            with st.expander("Raw Python output"):
                st.code(output)

    if task == "volatility_comparison":
        saved_signature = st.session_state.get("volatility_comparison_signature")
        saved_results = st.session_state.get("volatility_comparison_results")
        if saved_results and saved_signature == comparison_signature:
            render_volatility_comparison(saved_results)
        elif saved_results:
            st.info("The saved comparison used different settings. Run the analysis again to update the table.")
