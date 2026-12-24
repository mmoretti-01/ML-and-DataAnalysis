"""Update the Yahoo Finance archive using the saved Archive page settings."""

from data.archive.settings import settings_for
from data.providers.yahoo import DATA_FILE, update_price_array


DEFAULT_TICKERS = ("NVDA", "AMD", "AVGO")
DEFAULT_DAYS = 6
DEFAULT_INTERVAL = "1m"


def main():
    settings = settings_for("Stocks", DEFAULT_TICKERS, DEFAULT_DAYS, DEFAULT_INTERVAL)
    update_price_array(tickers=settings["tickers"], days=settings["days"], interval=settings["interval"], output=DATA_FILE)


if __name__ == "__main__":
    main()
