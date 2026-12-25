"""Shared choices and small UI helpers for the Streamlit pages."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from analysis.candle_features import OHLCV_FEATURES, TRADE_FEATURES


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
    "Volatility only": "plot_volatility_only",
    "Feature analysis": "plot_features",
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
    "return": {"Linear regression": "linear_regression", "Decision tree": "decision_tree", "Random forest": "random_forest", "Gradient boosting": "gradient_boosting"},
    "volatility": {"Linear regression": "linear_regression", "Decision tree": "decision_tree", "Random forest": "random_forest", "Gradient boosting": "gradient_boosting"},
    "kou_parameters": {"Linear regression": "linear_regression", "Decision tree": "decision_tree", "Random forest": "random_forest"},
}


def history_limit(market, interval):
    if market == "Stocks" and interval == "1m":
        return 7
    if market == "Stocks" and interval in {"5m", "15m", "30m"}:
        return 60
    return 365


def read_archive_info(data_file, infer_interval=False):
    with np.load(data_file, allow_pickle=False) as saved:
        interval = str(saved["interval"].item()) if "interval" in saved.files else ""
        timestamps = saved["timestamps"]
        inferred = False
        if infer_interval and not interval and len(timestamps) > 1:
            times = pd.to_datetime(timestamps, utc=True)
            minutes = int(times.to_series().diff().mode().iloc[0].total_seconds() / 60)
            if minutes > 0 and 1440 % minutes == 0:
                interval = "1d" if minutes == 1440 else f"{minutes}m"
                inferred = True
        return {
            "inferred": inferred,
            "candle_features": OHLCV_FEATURES + TRADE_FEATURES if "Trades" in saved["information"] else OHLCV_FEATURES,
            "tickers": saved["tickers"].astype(str).tolist(),
            "interval": interval,
            "start": str(timestamps[0]),
            "end": str(timestamps[-1]),
            "rows": len(timestamps),
            "days": max(1, (pd.Timestamp(str(timestamps[-1])) - pd.Timestamp(str(timestamps[0]))).days),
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


def format_score(task, name, value):
    return f"{value:.4f}" if task == "volatility" and name.endswith("QLIKE") else format_metric(task, value)


def compact_metric_name(name):
    if " · " in name:
        return name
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


def kou_controls(interval_minutes, window_days, horizon_days):
    minutes = [interval_minutes] + [m for m in (5, 15, 30, 60) if m > interval_minutes and m % interval_minutes == 0]
    sampling = st.selectbox("Kou return interval (minutes)", minutes)
    st.caption(f"Predict the {window_days}-day estimate ending {horizon_days} day(s) ahead. Each prediction uses the five current pricing parameters.")
    return sampling // interval_minutes


def show_kou_boundaries(counts, windows):
    if counts:
        details = ", ".join(f"{name.replace('_', ' ')} ({count}/{windows})" for name, count in counts.items())
        st.warning(f"Kou estimates reached fitting limits. Low errors may reflect these limits. {details}")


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
        show_kou_boundaries(results["kou_boundary_counts"], results["kou_window_count"])
        st.caption("Lower is better. Persistence uses the current estimate at each forecast date. Scores measure rolling parameter errors, not option price errors.")
        st.dataframe(rows, hide_index=True, width="stretch")
    elif task == "volatility":
        rows = {}
        for name, value in final_scores.items():
            model_name, metric_name = name.split(" · ")
            rows.setdefault(model_name, {"Model": model_name})[metric_name] = format_score(task, name, value)
        st.subheader("Final holdout comparison")
        st.caption("MAE is measured in volatility units. Lower QLIKE is better for variance forecasts.")
        st.dataframe(list(rows.values()), hide_index=True, width="stretch")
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
            row = {"Parameter": target.removeprefix("future_"), "Rolling estimate at expiry": format_metric(task, actual)}
            row.update({name.replace("_", " ").title(): format_metric(task, values[target]) for name, values in forecast["predicted_parameters"].items()})
            forecast_rows.append(row)
        st.subheader("Last holdout forecasted Kou parameters")
        st.dataframe(forecast_rows, hide_index=True, width="stretch")
        st.caption(f"Forecast origin: {forecast['timestamp']:%Y-%m-%d %H:%M} UTC · forecast period ends: {forecast['target_end']:%Y-%m-%d %H:%M} UTC")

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
            row.update({compact_metric_name(name): format_score(task, name, value) for name, value in fold["scores"].items()})
            fold_rows.append(row)
        average_row = {"Fold": "Average", "Test window": "—", "Train rows": "—", "Test rows": "—"}
        average_row.update({compact_metric_name(name): format_score(task, name, value) for name, value in results["validation_average"].items()})
        fold_rows.append(average_row)
        final_row = {
            "Fold": "Final holdout",
            "Test window": f"{test_start:%b %d}–{test_end:%b %d, %Y}",
            "Train rows": f"{final_test['training_rows']:,}",
            "Test rows": f"{final_test['test_rows']:,}",
        }
        final_row.update({compact_metric_name(name): format_score(task, name, value) for name, value in final_scores.items()})
        fold_rows.append(final_row)
        st.dataframe(fold_rows, hide_index=True, width="stretch")


def render_volatility_comparison(results):
    st.subheader("Realized volatility model comparison")
    st.caption("MAE is measured in volatility units. QLIKE scores variance forecasts. Lower is better for both metrics.")
    st.caption("Within each horizon, every model uses identical walk-forward folds and final test dates. Each horizon has its own forecast origins so its outcomes are fully observed.")
    for section, score_key in (("Average validation scores", "validation_average"), ("Final holdout scores", "final_test")):
        rows = {}
        column_scores = {}
        for horizon, result in results.items():
            scores = result[score_key] if score_key == "validation_average" else result[score_key]["scores"]
            for name, value in scores.items():
                model_name, metric_name = name.split(" · ")
                row = rows.setdefault(model_name, {"Model": model_name})
                column = f"{horizon} {metric_name}"
                row[column] = format_score("volatility", name, value)
                column_scores.setdefault(column, {})[model_name] = value

        def highlight_best_and_worst(row):
            styles = []
            for column in row.index:
                values = column_scores.get(column, {})
                value = values.get(row["Model"])
                if value is None:
                    styles.append("")
                elif value == min(values.values()):
                    styles.append("background-color: #174b35; color: #b7f5ce")
                elif value == max(values.values()):
                    styles.append("background-color: #572b30; color: #ffc0c5")
                else:
                    styles.append("")
            return styles

        st.markdown(f"**{section}**")
        table = pd.DataFrame(list(rows.values()))
        st.dataframe(table.style.apply(highlight_best_and_worst, axis=1), hide_index=True, width="stretch")
    holdout_windows = ", ".join(f"{horizon}: {result['final_test']['test_start']:%Y-%m-%d}–{result['final_test']['test_end']:%Y-%m-%d} UTC" for horizon, result in results.items())
    st.caption(f"Final holdout windows by horizon · {holdout_windows}")
