"""Read and write local settings for the downloadable market archives."""

import json
from pathlib import Path


SETTINGS_FILE = Path(__file__).resolve().parents[1] / "local" / "archive_settings.json"


def load_archive_settings():
    if not SETTINGS_FILE.exists():
        return {}
    return json.loads(SETTINGS_FILE.read_text())


def save_archive_settings(market, tickers, days, interval):
    settings = load_archive_settings()
    settings[market] = {"tickers": list(tickers), "days": int(days), "interval": interval}
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2) + "\n")


def settings_for(market, default_tickers, default_days, default_interval):
    return load_archive_settings().get(market, {"tickers": list(default_tickers), "days": default_days, "interval": default_interval})
