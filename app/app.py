"""Local Streamlit interface for the Quant stocks and crypto workflows."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from data.crypto_data_export import DATA_FILE as CRYPTO_DATA_FILE
from data.crypto_data_export import export_crypto_price_array
from data.data_export import DATA_FILE as STOCK_DATA_FILE
from data.data_export import export_price_array
from ml.train_models import train_models
from plots import (
    compare_stocks,
    plot_high_low,
    plot_high_low_range,
    plot_returns,
    plot_rolling_correlation,
    plot_stock,
    plot_volatility,
)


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
MODELS_BY_TASK = {"direction": {"Logistic regression": "logistic_regression", "Decision tree": "decision_tree"}, "return": {"Linear regression": "linear_regression", "Decision tree": "decision_tree"}, "volatility": {"Linear regression": "linear_regression", "Decision tree": "decision_tree"}}


def run_plot(market, plot_kind, ticker, second_ticker, interval, days, window, progress_callback=None):
    tickers = (ticker, second_ticker) if plot_kind in {
        "compare_stocks", "plot_rolling_correlation"
    } else (ticker,)
    data_file = STOCK_DATA_FILE if market == "Stocks" else CRYPTO_DATA_FILE

    if market == "Stocks":
        export_price_array(
            tickers=tickers, days=days, interval=interval,
            progress_callback=progress_callback,
        )
    else:
        export_crypto_price_array(
            tickers=tickers, days=days, interval=interval,
            progress_callback=progress_callback,
        )

    compress_gaps = market == "Stocks"
    if plot_kind == "plot_stock":
        return plot_stock(ticker, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind == "compare_stocks":
        return compare_stocks(tickers, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind == "plot_high_low":
        return plot_high_low(ticker, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind == "plot_returns":
        return plot_returns(ticker, interval, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind == "plot_high_low_range":
        return plot_high_low_range(ticker, interval, data_file=data_file, compress_gaps=compress_gaps)
    if plot_kind == "plot_volatility":
        return plot_volatility(ticker, window, interval, data_file=data_file, compress_gaps=compress_gaps)
    return plot_rolling_correlation(
        ticker, second_ticker, window, interval,
        data_file=data_file, compress_gaps=compress_gaps,
    )


def history_limit(market, interval):
    if market == "Stocks" and interval == "1m":
        return 7
    if market == "Stocks" and interval in {"5m", "15m", "30m"}:
        return 60
    return 365


def scaled_progress(progress_bar, status, start, end):
    def update(fraction, message):
        fraction = max(0.0, min(1.0, fraction))
        value = start + (end - start) * fraction
        progress_bar.progress(int(value * 100), text=message)
        status.caption(f"{int(value * 100)}% · {message}")

    return update


def format_metric(task, value):
    if task == "direction":
        return f"{value:.1%}"
    if task == "return":
        return f"{value:.4f}%"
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

    st.caption(
        f"{results['target_ticker']} · {task.title()} · {results['horizon']} {results['interval']} bars · "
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


st.set_page_config(page_title="No Idea", page_icon="📈", layout="wide")
st.title("No Idea")
st.caption("Choose a market, configure an analysis, and run it locally.")

market = st.sidebar.selectbox("Market", ("Stocks", "Crypto"))
tickers = STOCK_TICKERS if market == "Stocks" else CRYPTO_TICKERS
interval_options = ("1m", "5m", "15m", "30m", "1h", "1d")
mode = st.sidebar.radio("Analysis", ("Plot", "Machine learning"))

if mode == "Plot":
    with st.sidebar.expander("Plot setup", expanded=True):
        plot_label = st.selectbox("Plot", tuple(PLOT_OPTIONS))
        plot_kind = PLOT_OPTIONS[plot_label]
        ticker = st.selectbox("Ticker", tickers, index=tickers.index("NVDA") if market == "Stocks" else 0)
        second_ticker = ticker
        if plot_kind in {"compare_stocks", "plot_rolling_correlation"}:
            available_second = tuple(item for item in tickers if item != ticker)
            second_ticker = st.selectbox("Second ticker", available_second)
    with st.sidebar.expander("Data range", expanded=True):
        interval = st.selectbox("Bar interval", interval_options, index=0)
        max_days = history_limit(market, interval)
        days = st.slider(
            "History (days)", min_value=1, max_value=max_days,
            value=min(6 if market == "Stocks" else 40, max_days),
        )
    window = 30
    if plot_kind in {"plot_volatility", "plot_rolling_correlation"}:
        with st.sidebar.expander("Plot settings", expanded=True):
            window = st.slider("Rolling window (bars)", min_value=2, max_value=500, value=30)

    if st.button("Run plot", type="primary"):
        log = StringIO()
        progress_bar = st.progress(0, text="Starting plot…")
        status = st.empty()
        report_progress = scaled_progress(progress_bar, status, 0.02, 0.78)
        try:
            with st.spinner("Fetching data and creating plot…"), redirect_stdout(log), redirect_stderr(log):
                plot_file = run_plot(
                    market, plot_kind, ticker, second_ticker, interval, days, window,
                    progress_callback=report_progress,
                )
            scaled_progress(progress_bar, status, 0, 1)(0.84, "Rendering plot")
            st.success("Plot complete")
            st.image(str(plot_file), caption=Path(plot_file).name, width="stretch")
            scaled_progress(progress_bar, status, 0, 1)(1, "Complete")
        except Exception as error:
            st.error(f"The plot could not be completed: {error}")
        output = log.getvalue().strip()
        if output:
            with st.expander("Python output"):
                st.code(output)
else:
    with st.sidebar.expander("Prediction", expanded=True):
        target_ticker = st.selectbox(
            "Target ticker", tickers, index=tickers.index("NVDA") if market == "Stocks" else 0
        )
        task = st.selectbox("Prediction target", ("direction", "return", "volatility"))
    with st.sidebar.expander("Models and input features", expanded=True):
        model_options = dict(MODELS_BY_TASK[task])
        if market == "Stocks":
            model_options.pop("HAR-RV benchmark", None)
        model_labels = st.multiselect("Models", tuple(model_options), default=("Decision tree",))
        model_names = tuple(MODELS_BY_TASK[task][label] for label in model_labels)
        tree_max_depth = st.slider("Tree max depth", min_value=1, max_value=10, value=3)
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
        max_days = history_limit(market, interval)
        default_days = max(6 if market == "Stocks" else 40, max(har_windows_days, default=1) + 14 + 2 * 7 + 7) if har_windows_days else (6 if market == "Stocks" else 40)
        days = st.slider(
            "History (days)", min_value=1, max_value=max_days,
            value=min(default_days, max_days),
        )
    with st.sidebar.expander("Feature windows", expanded=False):
        horizon = st.slider("Prediction horizon (bars)", min_value=1, max_value=1440, value=60)
        volatility_window = st.slider("Volatility window (bars)", min_value=2, max_value=500, value=30)
        correlation_window = st.slider("Correlation window (bars)", min_value=2, max_value=500, value=30)
    with st.sidebar.expander("Walk-forward evaluation", expanded=True):
        minimum_train_days = 3 if market == "Stocks" else 14
        minimum_train_days += max(har_windows_days, default=1) if har_windows_days else 0
        maximum_test_days = max(1, min(90, days - minimum_train_days - 1))
        test_days = st.slider("Test period (days)", min_value=1, max_value=maximum_test_days, value=min(1 if market == "Stocks" else 7, maximum_test_days))
        maximum_final_test_days = max(1, min(90, days - minimum_train_days - test_days))
        final_test_days = st.slider("Final test period (days)", min_value=1, max_value=maximum_final_test_days, value=min(test_days, maximum_final_test_days))
        maximum_validation_folds = (days - minimum_train_days - final_test_days) // test_days
        validation_folds = st.slider("Validation folds", min_value=1, max_value=max(1, min(10, maximum_validation_folds)), value=min(1 if market == "Stocks" else 2, max(1, maximum_validation_folds)))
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
                    export_price_array(
                        tickers=all_tickers, days=days, interval=interval,
                        progress_callback=report_fetch_progress,
                    )
                else:
                    export_crypto_price_array(
                        tickers=all_tickers, days=days, interval=interval,
                        progress_callback=report_fetch_progress,
                    )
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
