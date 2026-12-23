"""Shared choices and small UI helpers for the Streamlit pages."""

from pathlib import Path

import numpy as np
import streamlit as st


STOCK_TICKERS = (
    "MSFT", "GOOGL", "AMZN", "META", "ORCL", "PLTR", "NVDA", "AMD",
    "AVGO", "TSM", "ASML", "MU", "ANET", "DELL", "VRT", "ETN",
    "EQIX", "DLR", "CEG",
)
CRYPTO_TICKERS = (
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "TRXUSDT", "DOGEUSDT", "ADAUSDT",
    "LINKUSDT", "AVAXUSDT", "LTCUSDT", "BCHUSDT", "DOTUSDT",
)
PLOT_OPTIONS = {
    "Price": "plot_stock",
    "Compare two tickers": "compare_stocks",
    "High and low prices": "plot_high_low",
    "Returns": "plot_returns",
    "High-low range": "plot_high_low_range",
    "Volatility": "plot_volatility",
    "Rolling correlation": "plot_rolling_correlation",
}
ML_FEATURES = (
    "simple_return",
    "rolling_volatility",
    "past_positive_semivolatility",
    "past_negative_semivolatility",
    "past_signed_semivolatility",
)
MODELS_BY_TASK = {
    "direction": {"Logistic regression": "logistic_regression", "Decision tree": "decision_tree"},
    "return": {"Linear regression": "linear_regression", "Decision tree": "decision_tree"},
    "volatility": {"Linear regression": "linear_regression", "Decision tree": "decision_tree"},
    "kou_parameters": {"Linear regression": "linear_regression", "Decision tree": "decision_tree"},
}


def history_limit(market, interval):
    if market == "Stocks" and interval == "1m":
        return 7
    if market == "Stocks" and interval in {"5m", "15m", "30m"}:
        return 60
    return 365


def read_archive_info(data_file):
    with np.load(data_file, allow_pickle=False) as saved:
        interval = str(saved["interval"].item()) if "interval" in saved.files else ""
        interval_minutes = int(interval[:-1]) * {"m": 1, "h": 60, "d": 1440}[interval[-1]] if interval else 0
        timestamps = saved["timestamps"]
        return {
            "tickers": saved["tickers"].astype(str).tolist(),
            "interval": interval,
            "start": str(timestamps[0]),
            "end": str(timestamps[-1]),
            "rows": len(timestamps),
            "days": max(1, int((len(timestamps) - 1) * interval_minutes / 1440)),
        }


read_crypto_archive_info = read_archive_info


def scaled_progress(progress_bar, status, start, end):
    def update(fraction, message):
        fraction = max(0.0, min(1.0, fraction))
        value = start + (end - start) * fraction
        progress_bar.progress(int(value * 100), text=message)
        status.caption(f"{int(value * 100)}% · {message}")

    return update


def copy_widget_value(source_key, destination_key):
    st.session_state[destination_key] = st.session_state[source_key]


def slider_with_number(label, min_value, max_value, value, key, step=1):
    slider_key = f"{key}_slider"
    number_key = f"{key}_number"
    current_value = st.session_state.get(number_key, st.session_state.get(slider_key, value))
    current_value = max(min_value, min(max_value, current_value))
    st.session_state[slider_key] = current_value
    st.session_state[number_key] = current_value
    slider_column, number_column = st.columns((4, 1))
    slider_column.slider(label, min_value=min_value, max_value=max_value, step=step, key=slider_key, on_change=copy_widget_value, args=(slider_key, number_key))
    number_column.number_input(label, min_value=min_value, max_value=max_value, step=step, key=number_key, on_change=copy_widget_value, args=(number_key, slider_key), label_visibility="collapsed")
    return st.session_state[number_key]


def format_metric(task, value):
    if task == "direction":
        return f"{value:.1%}"
    if task == "return":
        return f"{value:.4f}%"
    if task == "kou_parameters":
        return f"{value:.5g}"
    return f"{value * 100:.4f}%"


def compact_metric_name(name):
    if "median return" in name.lower():
        return "Median baseline"
    if "zero return" in name.lower():
        return "Zero baseline"
    if "majority direction" in name.lower():
        return "Majority baseline"
    if "persistence volatility" in name.lower():
        return "Persistence baseline"
    if "har-rv" in name.lower():
        return "HAR-RV"
    if name.startswith("Decision Tree"):
        return "Decision Tree"
    if name.startswith("Logistic Regression"):
        return "Logistic Reg."
    if name.startswith("Linear Regression"):
        return "Linear Reg."
    return name


def render_ml_results(results):
    task = results["task"]
    final_test = results["final_test"]
    final_scores = final_test["scores"]
    if task == "kou_parameters":
        rows = []
        for name, value in final_scores.items():
            model_name, parameter_name = name.split(" · ")
            parameter_name = parameter_name.removesuffix(" MAE")
            row = next((item for item in rows if item["Parameter"] == parameter_name), None)
            if row is None:
                row = {"Parameter": parameter_name}
                rows.append(row)
            row[model_name] = format_metric(task, value)
        st.subheader("Final holdout: Kou parameter MAE")
        st.caption("Lower is better. Persistence carries the last training estimate forward; each model predicts all six parameters together.")
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        benchmark_scores = [(name, value) for name, value in final_scores.items() if "baseline" in name.lower() or "benchmark" in name.lower()]
        baseline_score = benchmark_scores[0][1]
        model_scores = [(name, value) for name, value in final_scores.items() if "baseline" not in name.lower() and "benchmark" not in name.lower()]
        st.subheader("Final holdout test: benchmarks vs models")
        metric_columns = st.columns(len(benchmark_scores) + len(model_scores))
        for column, (name, value) in zip(metric_columns, benchmark_scores):
            with column:
                st.metric(name, format_metric(task, value))
        for column, (name, value) in zip(metric_columns[len(benchmark_scores):], model_scores):
            improvement = value - baseline_score if task == "direction" else baseline_score - value
            improvement *= 100 if task in {"direction", "volatility"} else 1
            with column:
                if abs(improvement) < 0.005:
                    st.metric(name, format_metric(task, value), delta="No change vs baseline", delta_color="off")
                else:
                    st.metric(name, format_metric(task, value), delta=f"{improvement:+.2f} pp vs baseline")

    task_label = "Kou parameter estimates" if task == "kou_parameters" else task.title()
    st.caption(
        f"{results['target_ticker']} · {task_label} · {results['horizon']} {results['interval']} bars · "
        f"Features: {', '.join(results['features'])}"
    )
    test_start = final_test["test_start"]
    test_end = final_test["test_end"]
    st.caption(
        f"Final test window: {test_start:%Y-%m-%d %H:%M} to {test_end:%Y-%m-%d %H:%M} UTC "
        f"({final_test['requested_days']} requested days)"
    )
    detail_columns = st.columns(2)
    detail_columns[0].metric("Training rows", f"{final_test['training_rows']:,}")
    detail_columns[1].metric("Test rows", f"{final_test['test_rows']:,}")

    if task == "volatility":
        last_forecast = final_test["last_forecast"]
        st.subheader("Last final-holdout volatility forecast")
        forecast_columns = st.columns(len(last_forecast["predictions"]) + 1)
        for column, (model_name, prediction) in zip(forecast_columns, last_forecast["predictions"].items()):
            with column:
                st.metric(f"{model_name.replace('_', ' ').title()} · forecast", format_metric(task, prediction))
        with forecast_columns[-1]:
            st.metric("Realized volatility", format_metric(task, last_forecast["actual_volatility"]))
        st.caption(
            f"Forecast origin: {last_forecast['timestamp']:%Y-%m-%d %H:%M} UTC · "
            f"Outcome ends: {last_forecast['target_end']:%Y-%m-%d %H:%M} UTC · "
            f"Spot price at origin: {last_forecast['spot_price']:.4f}"
        )
    if task == "kou_parameters":
        forecast = final_test["last_forecast"]
        forecast_rows = []
        for target, actual in forecast["actual_parameters"].items():
            row = {"Parameter": target.removeprefix("future_"), "Estimated at target date": format_metric(task, actual)}
            row.update({name.replace("_", " ").title(): format_metric(task, values[target]) for name, values in forecast["predicted_parameters"].items()})
            forecast_rows.append(row)
        st.subheader("Last holdout forecasted Kou parameters")
        st.dataframe(forecast_rows, hide_index=True, width="stretch")
        st.caption(f"Forecast origin: {forecast['timestamp']:%Y-%m-%d %H:%M} UTC · target estimate date: {forecast['target_end']:%Y-%m-%d %H:%M} UTC")

    with st.expander("Validation folds and final holdout"):
        st.caption("Accuracy is higher-is-better; MAE is lower-is-better. Each date range shows the first and last test observations.")
        fold_rows = []
        for fold in results["validation_folds"]:
            row = {
                "Fold": f"Validation {fold['fold']}",
                "Test window": f"{fold['test_start']:%b %d}–{fold['test_end']:%b %d, %Y}",
                "Train rows": f"{fold['training_rows']:,}",
                "Test rows": f"{fold['test_rows']:,}",
            }
            row.update({compact_metric_name(name): format_metric(task, value) for name, value in fold["scores"].items()})
            fold_rows.append(row)
        average_row = {"Fold": "Average", "Test window": "—", "Train rows": "—", "Test rows": "—"}
        average_row.update({compact_metric_name(name): format_metric(task, value) for name, value in results["validation_average"].items()})
        fold_rows.append(average_row)
        final_row = {
            "Fold": "Final holdout",
            "Test window": f"{test_start:%b %d}–{test_end:%b %d, %Y}",
            "Train rows": f"{final_test['training_rows']:,}",
            "Test rows": f"{final_test['test_rows']:,}",
        }
        final_row.update({compact_metric_name(name): format_metric(task, value) for name, value in final_scores.items()})
        fold_rows.append(final_row)
        st.dataframe(fold_rows, hide_index=True, width="stretch")
