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
Black–Scholes implied volatility from Black–Scholes or Kou model-value pricing;
its ML forecast controls use the same walk-forward training code as the ML page.
