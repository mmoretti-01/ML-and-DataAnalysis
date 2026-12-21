# Quant Explorer

Install the project's dependencies from the Quant folder:

```bash
python -m pip install -r requirements.txt
```

Start the local browser app from the Quant folder:

```bash
python -m streamlit run app/app.py
```

Streamlit prints a local address and normally opens it in your browser. The app
fetches market data when you click a run button, then shows plots or captured
Python output on the page. A progress bar reports completed data requests and,
for ML, completed validation and final test runs.
