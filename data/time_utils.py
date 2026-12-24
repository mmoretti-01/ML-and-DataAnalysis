"""Time conversions for fixed-length candles and 24-hour days."""


def interval_to_minutes(interval):
    units = {"m": 1, "h": 60, "d": 1440}
    if interval[-1:] not in units or not interval[:-1].isdigit() or int(interval[:-1]) < 1:
        raise ValueError(f"Invalid candle interval: {interval}")
    return int(interval[:-1]) * units[interval[-1]]


def days_to_bars(days, interval_minutes):
    if interval_minutes <= 0 or 1440 % interval_minutes:
        raise ValueError("The candle interval must divide a 24-hour day evenly.")
    return days * (1440 // interval_minutes)


def bars_to_days(bars, interval_minutes):
    return bars * interval_minutes / 1440
