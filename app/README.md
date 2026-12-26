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

Choose **Strategies → FEM playground** to edit payoff heights at equally
spaced strikes. The app prices calls with Black–Scholes at zero interest
and compares their cost with a separate lognormal forecast. Enter the
forecast mean at expiration and annual volatility. **Match market
assumptions** sets the mean to spot and uses the market volatility.
Expected profit should then be zero for any shape, up to numerical error.
Changing the grid resets the weights. All prices are simulated.
