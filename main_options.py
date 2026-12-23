from options.black_scholes import call_price, implied_volatility, put_price


OPTION_TYPE = "call"  # Choose "call" or "put".
SPOT_PRICE = 100.0
STRIKE_PRICE = 100.0
TIME_TO_EXPIRY_DAYS = 30
RISK_FREE_RATE = 0.04
ASSUMED_VOLATILITY = 0.25
MARKET_OPTION_PRICE = 3.50


def main():
    time_to_expiry = TIME_TO_EXPIRY_DAYS / 365
    price_function = call_price if OPTION_TYPE == "call" else put_price
    theoretical_price = price_function(SPOT_PRICE, STRIKE_PRICE, time_to_expiry, RISK_FREE_RATE, ASSUMED_VOLATILITY)
    implied_vol = implied_volatility(MARKET_OPTION_PRICE, SPOT_PRICE, STRIKE_PRICE, time_to_expiry, RISK_FREE_RATE, OPTION_TYPE)
    print(f"Theoretical {OPTION_TYPE} price: {theoretical_price:.4f}")
    print(f"Implied volatility from market price: {implied_vol:.2%}")


if __name__ == "__main__":
    main()
