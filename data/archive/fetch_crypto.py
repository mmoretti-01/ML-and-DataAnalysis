"""Update the crypto archive using settings from the crypto entrypoint."""

from data.providers.binance import DATA_FILE, update_crypto_price_array
from data.archive.settings import settings_for
from entrypoints.main_crypto import CRYPTO_DATA_DAYS, CRYPTO_DATA_INTERVAL, CRYPTO_DATA_TICKERS


def main():
    settings = settings_for("Crypto", CRYPTO_DATA_TICKERS, CRYPTO_DATA_DAYS, CRYPTO_DATA_INTERVAL)
    update_crypto_price_array(tickers=settings["tickers"], days=settings["days"], interval=settings["interval"], output=DATA_FILE)


if __name__ == "__main__":
    main()
