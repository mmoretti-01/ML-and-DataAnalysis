# Analysis

Put functions here that calculate derived values from the raw array in `data/local/stock_data.npz`.

Keep data fetching in `data/` and plotting in `plots/functions/`. Analysis functions can return values for plotting without changing the saved raw data.

`returns.py` contains the first derived calculation: simple returns between consecutive prices.
`price_range.py` calculates the High–Low range within each price interval.
`volatility.py` calculates rolling standard deviation and positive/negative semivolatility across a chosen number of returns.

## Preparing aligned ML inputs

The calculations in this folder return one-dimensional NumPy arrays. `simple_returns(prices)` is aligned to the later price in each pair, so its first result is the move from price 0 to price 1. Rolling volatility and correlation results are aligned to the final return in each window. Missing data in a window produces `NaN` rather than a feature calculated from a shortened window.

`forward_direction(prices, horizon=15)` is a starter target: result `i` compares price `i` with price `i + horizon` and is aligned to the starting price. It returns 1 for an increase, 0 for flat or down, and `NaN` for incomplete price windows. Here `horizon` means observations, so with one-minute bars it means 15 consecutive one-minute observations. This function prepares labels only; a later dataset-building step will need to align the rolling features with these labels and split rows by time.
