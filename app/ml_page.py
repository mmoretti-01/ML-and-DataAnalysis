"""ML controls, data fetching, and walk-forward evaluation display."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import math

import streamlit as st

from data.crypto_data_export import DATA_FILE as CRYPTO_DATA_FILE
from data.crypto_data_export import export_crypto_price_array
from data.data_export import DATA_FILE as STOCK_DATA_FILE
from data.data_export import export_price_array
from ml.train_models import train_models

from app.common import ML_FEATURES, MODELS_BY_TASK, history_limit, render_ml_results, scaled_progress, slider_with_number


def render_ml_page(market, tickers):
    interval_options = ("1m", "5m", "15m", "30m", "1h", "1d")
    with st.sidebar.expander("Prediction", expanded=True):
        target_ticker = st.selectbox("Target ticker", tickers, index=tickers.index("NVDA") if market == "Stocks" else 0)
        task = st.selectbox("Prediction target", ("direction", "return", "volatility"))
    with st.sidebar.expander("Models and input features", expanded=True):
        model_options = dict(MODELS_BY_TASK[task])
        if market == "Stocks":
            model_options.pop("HAR-RV benchmark", None)
        model_labels = st.multiselect("Models", tuple(model_options), default=("Decision tree",))
        model_names = tuple(MODELS_BY_TASK[task][label] for label in model_labels)
        tree_max_depth = slider_with_number("Tree max depth", min_value=1, max_value=10, value=3, key="tree_max_depth")
        har_windows_days = st.multiselect("HAR-RV windows (calendar days)", tuple(range(1, 91)), default=(1, 7, 30)) if task == "volatility" and market == "Crypto" else ()
        if har_windows_days:
            st.caption("For a standard next-day HAR-RV forecast, choose 1-hour bars and a 24-bar horizon.")
        selected_features = st.multiselect(
            "Input features",
            (*ML_FEATURES, *(f"correlation_{ticker.lower()}" for ticker in tickers if ticker != target_ticker)),
            default=("simple_return", "rolling_volatility"),
        )
    with st.sidebar.expander("Data range", expanded=True):
        interval = st.selectbox("Bar interval", interval_options, index=0)
        interval_minutes = int(interval[:-1]) * {"m": 1, "h": 60, "d": 1440}[interval[-1]]
        bars_per_day = 1440 // interval_minutes
        maximum_horizon = 7 * bars_per_day if task == "volatility" else 1440
        horizon = slider_with_number("Prediction horizon (bars)", min_value=1, max_value=maximum_horizon, value=min(60, maximum_horizon), key="prediction_horizon")
        horizon_days = max(1, math.ceil(horizon / bars_per_day))
        if task == "volatility":
            st.caption(f"Maximum: 7 days ({maximum_horizon:,} bars at {interval}). Current horizon: about {horizon / bars_per_day:.2f} days.")
        max_days = history_limit(market, interval)
        minimum_block_days = horizon_days + 1 if task == "volatility" else 1
        default_block_days = max(7, horizon_days + 7) if task == "volatility" else (1 if market == "Stocks" else 7)
        minimum_train_days = 3 if market == "Stocks" else 14
        minimum_train_days += max(har_windows_days, default=1) if har_windows_days else 0
        default_days = minimum_train_days + 2 * default_block_days + 14
        days = slider_with_number("History (days)", min_value=1, max_value=max_days, value=min(max(6 if market == "Stocks" else 40, default_days), max_days), key="ml_history_days")
    with st.sidebar.expander("Feature windows", expanded=False):
        volatility_window = slider_with_number("Volatility window (bars)", min_value=2, max_value=500, value=30, key="volatility_window")
        correlation_window = slider_with_number("Correlation window (bars)", min_value=2, max_value=500, value=30, key="correlation_window")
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

    if st.button("Run ML analysis", type="primary", disabled=not selected_features or not model_names or not has_enough_history):
        related_tickers = tuple(
            ticker for ticker in tickers
            if ticker != target_ticker and f"correlation_{ticker.lower()}" in selected_features
        )
        all_tickers = (target_ticker, *related_tickers)
        data_file = STOCK_DATA_FILE if market == "Stocks" else CRYPTO_DATA_FILE
        log = StringIO()
        progress_bar = st.progress(0, text="Starting ML analysis…")
        status = st.empty()
        report_fetch_progress = scaled_progress(progress_bar, status, 0.02, 0.48)
        report_model_progress = scaled_progress(progress_bar, status, 0.50, 0.99)
        try:
            with st.spinner("Fetching data and running the model…"), redirect_stdout(log), redirect_stderr(log):
                if market == "Stocks":
                    export_price_array(tickers=all_tickers, days=days, interval=interval, progress_callback=report_fetch_progress)
                else:
                    export_crypto_price_array(tickers=all_tickers, days=days, interval=interval, progress_callback=report_fetch_progress)
                results = train_models(
                    target_ticker=target_ticker,
                    related_tickers=related_tickers,
                    volatility_window=volatility_window,
                    correlation_window=correlation_window,
                    horizon=horizon,
                    interval=interval,
                    task=task,
                    model_names=model_names,
                    tree_max_depth=tree_max_depth,
                    har_windows_days=har_windows_days,
                    features=selected_features,
                    data_file=data_file,
                    test_days=test_days,
                    validation_folds=validation_folds,
                    final_test_days=final_test_days,
                    progress_callback=report_model_progress,
                )
            st.success("ML analysis complete")
            scaled_progress(progress_bar, status, 0, 1)(1, "Complete")
            render_ml_results(results)
        except Exception as error:
            st.error(f"The ML analysis could not be completed: {error}")
        output = log.getvalue().strip()
        if output:
            with st.expander("Raw Python output"):
                st.code(output)
