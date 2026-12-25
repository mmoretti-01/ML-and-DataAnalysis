"""One unit per leg, with entry prices and premiums supplied by the user."""

from .instruments import EuropeanCall, EuropeanPut, Underlying
from .portfolio import Portfolio
from .positions import Position


def covered_call(ticker, entry_price, strike, expiry, call_premium):
    underlying = Position(Underlying(ticker), 1, entry_price)
    call = Position(EuropeanCall(strike, expiry), -1, call_premium)
    return Portfolio([underlying, call])


def protective_put(ticker, entry_price, strike, expiry, put_premium):
    underlying = Position(Underlying(ticker), 1, entry_price)
    put = Position(EuropeanPut(strike, expiry), 1, put_premium)
    return Portfolio([underlying, put])


def long_straddle(strike, expiry, call_premium, put_premium):
    call = Position(EuropeanCall(strike, expiry), 1, call_premium)
    put = Position(EuropeanPut(strike, expiry), 1, put_premium)
    return Portfolio([call, put])
