"""Trading activity, trade imbalance and price ranges from completed candles."""

import numpy as np


OHLCV_FEATURES = ("relative_volume", "parkinson_volatility", "garman_klass_volatility", "close_location_value")
TRADE_FEATURES = ("relative_trade_count", "average_trade_size", "relative_average_trade_size", "trade_imbalance", "absolute_trade_imbalance", "rolling_trade_imbalance", "vwap_deviation", "amihud_illiquidity")


def ratio(values, denominator):
    return values / denominator.where(denominator > 0)


def relative(values, window):
    return ratio(values, values.shift(1).rolling(window).mean())


def add_candle_features(frame, candles, features, window):
    if features.isdisjoint(OHLCV_FEATURES + TRADE_FEATURES):
        return

    volume = candles["Volume"]
    close = candles["Close"]
    high = candles["High"]
    low = candles["Low"]

    if "relative_volume" in features:
        frame["relative_volume"] = relative(volume, window)
    if "close_location_value" in features:
        frame["close_location_value"] = ratio(2 * close - high - low, high - low).where(high != low, 0.0)

    if "parkinson_volatility" in features or "garman_klass_volatility" in features:
        squared_range = np.log(ratio(high, low)) ** 2
        if "parkinson_volatility" in features:
            frame["parkinson_volatility"] = np.sqrt(squared_range.rolling(window).mean() / (4 * np.log(2)))
        if "garman_klass_volatility" in features:
            squared_move = np.log(ratio(close, candles["Open"])) ** 2
            variance = 0.5 * squared_range - (2 * np.log(2) - 1) * squared_move
            frame["garman_klass_volatility"] = np.sqrt(variance.rolling(window).mean().clip(lower=0))

    if features.isdisjoint(TRADE_FEATURES):
        return
    if "Trades" not in candles:
        raise ValueError("Update the Binance archive to download trade counts, quote volume and taker volumes.")

    trades = candles["Trades"]
    quote_volume = candles["Quote volume"]
    if "relative_trade_count" in features:
        frame["relative_trade_count"] = relative(trades, window)
    if "average_trade_size" in features or "relative_average_trade_size" in features:
        size = ratio(quote_volume, trades)
        if "average_trade_size" in features:
            frame["average_trade_size"] = size
        if "relative_average_trade_size" in features:
            frame["relative_average_trade_size"] = relative(size, window)

    buy = candles["Taker buy base"]
    sell = volume - buy
    net_volume = buy - sell
    if "trade_imbalance" in features:
        frame["trade_imbalance"] = ratio(net_volume, volume)
    if "absolute_trade_imbalance" in features:
        frame["absolute_trade_imbalance"] = ratio(net_volume, volume).abs()
    if "rolling_trade_imbalance" in features:
        frame["rolling_trade_imbalance"] = ratio(net_volume.rolling(window).sum(), volume.rolling(window).sum())
    if "vwap_deviation" in features:
        vwap = ratio(quote_volume, volume)
        frame["vwap_deviation"] = np.log(ratio(close, vwap))
    if "amihud_illiquidity" in features:
        frame["amihud_illiquidity"] = ratio(frame["simple_return"].abs(), quote_volume / 1_000_000).rolling(window).mean()
