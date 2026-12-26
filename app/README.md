# No Idea

Install the project's dependencies from the Quant folder:

```bash
python -m pip install -r requirements.txt
```

Start the local browser app from the Quant folder:

```bash
python -m streamlit run app/app.py
```

Streamlit prints a local address and normally opens it in your browser. Choose
**Archive** to select stocks or crypto, tickers, bar interval, and how much
history to keep. Plot and ML pages read the saved archive, so run **Update
archive** there when you want to download or extend data. For ML, a progress
bar reports completed validation and final test runs. Options separates
Black–Scholes implied volatility from Black–Scholes, Kou and Heston model values.
Choose **Machine learning → Crypto → Heston** to compare historical
variance forecasts and inspect daily estimates. Choose **Options → Heston**
to price from a historical estimate, ML forecast or manual inputs.

Choose **Strategies** for manual expiration analysis without an archive.
Start with a covered call, protective put, long straddle or an empty custom
portfolio. Edit the table to change positions, add a row at the bottom or
select rows to delete. Changing strategy replaces the table. Use **Reset
example** to rebuild a preset at the current spot. All premiums are examples.

The expiration chart updates with the table. Hover to inspect values or
toggle individual legs, payoff, strikes and break-even prices. Clear
**Automatic range** in the sidebar to choose your own price limits.

Choose **Strategies → FEM playground** to explore simulated Black–Scholes
call premiums and a separate lognormal forecast. The market, forecast and
strike grid are shared across two modes.

- **Manual** lets you edit signed payoff heights. The boundary heights stay at zero.
- **Optimal** maximises expected profit with two choices. **Trading limits**
  caps the absolute net number of calls at each strike and the worst
  portfolio loss at expiration, including the net premium. Quantities may be
  fractional. **Max gross purchase cost** caps premiums paid for long calls
  without deducting sale proceeds. Enable **Limit gross purchase cost** to set it.
  The model ignores margin requirements. **L² norm**
  limits gross payoff size only.

Switching modes preserves your edits and limits. Changing the grid resets the
manual weights. **Replicating calls and unit hats** shows the positions for
the active mode. In **Optimal**, open **Densities & payoff shape** to
overlay the manual payoff. **Match market assumptions** sets the forecast
mean to spot and uses the market volatility. All shapes then have zero
expected profit under the assumed zero rates and frictionless trading.
