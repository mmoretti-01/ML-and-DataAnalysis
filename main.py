from data.data_export import DATA_FILE, export_price_array
from plots import (
    compare_stocks,
    plot_high_low,
    plot_high_low_range,
    plot_returns,
    plot_rolling_correlation,
    plot_stock,
    plot_volatility,
)


# Public stocks to fetch and make available for selection below.
STOCKS = [
    # Cloud platforms and AI software
    "MSFT", "GOOGL", "AMZN", "META", "ORCL", "PLTR",
    # AI chips, memory, and manufacturing
    "NVDA", "AMD", "AVGO", "TSM", "ASML", "MU",
    # Data-center networking and servers
    "ANET", "DELL",
    # Data centers, cooling, electrical equipment, and power
    "VRT", "ETN", "EQIX", "DLR", "CEG",
]

# How many recent calendar days of history to fetch and the spacing between prices.
YAHOO_DATA_DAYS = 60
YAHOO_DATA_INTERVAL = "1m"

# PLOT_NUMBER: 0 = run ML, 1 = single stock, 2 = compare two, 3 = High/Low, 4 = returns,
# 5 = range, 6 = volatility, 7 = rolling correlation
PLOT_TYPES = ["single_stock", "compare_stocks", "high_low", "returns", "high_low_range", "volatility", "rolling_correlation",]
PLOT_NUMBER = 0

# Stock choices use the order in STOCKS (1 = first ticker, 2 = second ticker, etc.).
FIRST_STOCK_NUMBER = 7
SECOND_STOCK_NUMBER = 8

# Consecutive returns used per volatility estimate.
VOLATILITY_WINDOW = 30
CORRELATION_WINDOW = 30

# Settings used only when PLOT_NUMBER is 0.
ML_TARGET_TICKER = "BTCUSDT"
AVAILABLE_CRYPTO_TICKERS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "TRXUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT", "LTCUSDT", "BCHUSDT", "DOTUSDT")
ML_RELATED_TICKERS = ("ETHUSDT", "BNBUSDT")
ML_TASK = "volatility"  # Choose "direction" or "volatility".
ML_HORIZON = 60  # Volatility over the next x units returns.
CRYPTO_DATA_DAYS = 300
CRYPTO_DATA_INTERVAL = "1m"
CRYPTO_TICKERS = (ML_TARGET_TICKER,) + ML_RELATED_TICKERS

def main():
    if PLOT_NUMBER == 0:
        from data.crypto_data_export import (DATA_FILE as CRYPTO_DATA_FILE, export_crypto_price_array,)
        from ml.train_models import train_models

        export_crypto_price_array(tickers=CRYPTO_TICKERS, days=CRYPTO_DATA_DAYS, interval=CRYPTO_DATA_INTERVAL,)
        train_models(target_ticker=ML_TARGET_TICKER, related_tickers=ML_RELATED_TICKERS, volatility_window=VOLATILITY_WINDOW, correlation_window=CORRELATION_WINDOW, horizon=ML_HORIZON, interval=CRYPTO_DATA_INTERVAL, task=ML_TASK, data_file=CRYPTO_DATA_FILE,)
        return

    export_price_array(tickers=STOCKS, days=YAHOO_DATA_DAYS, interval=YAHOO_DATA_INTERVAL)

    plot_type = PLOT_TYPES[PLOT_NUMBER - 1]
    first_stock = STOCKS[FIRST_STOCK_NUMBER - 1]

    if plot_type == "single_stock":
        saved_plot = plot_stock(first_stock)
    elif plot_type == "compare_stocks":
        second_stock = STOCKS[SECOND_STOCK_NUMBER - 1]
        saved_plot = compare_stocks([first_stock, second_stock])
    elif plot_type == "high_low":
        saved_plot = plot_high_low(first_stock)
    elif plot_type == "returns":
        saved_plot = plot_returns(first_stock, YAHOO_DATA_INTERVAL)
    elif plot_type == "high_low_range":
        saved_plot = plot_high_low_range(first_stock, YAHOO_DATA_INTERVAL)
    elif plot_type == "volatility":
        saved_plot = plot_volatility(first_stock, VOLATILITY_WINDOW, YAHOO_DATA_INTERVAL)
    elif plot_type == "rolling_correlation":
        second_stock = STOCKS[SECOND_STOCK_NUMBER - 1]
        saved_plot = plot_rolling_correlation(
            first_stock, second_stock, CORRELATION_WINDOW, YAHOO_DATA_INTERVAL
        )

    print(f"Saved high-resolution plot to {saved_plot}")


if __name__ == "__main__":
    main()
