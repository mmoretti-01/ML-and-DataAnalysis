"""Convert between editable rows and portfolio positions."""

import pandas as pd
import streamlit as st

from portfolio import EuropeanCall, EuropeanPut, Portfolio, Position, Underlying, covered_call, long_straddle, protective_put


INSTRUMENTS = {"Underlying": Underlying, "Call": EuropeanCall, "Put": EuropeanPut}


def example_portfolio(strategy, ticker, spot, expiry):
    # Scale the example premiums of 1,500 and 1,200 at a spot of 90,000.
    call_premium = round(1500 * spot / 90000, 2)
    put_premium = round(1200 * spot / 90000, 2)
    if strategy == "Covered call":
        return covered_call(ticker, spot, spot, expiry, call_premium)
    if strategy == "Protective put":
        return protective_put(ticker, spot, spot, expiry, put_premium)
    if strategy == "Long straddle":
        return long_straddle(spot, expiry, call_premium, put_premium)
    return Portfolio()


def portfolio_rows(portfolio):
    rows = []
    for position in portfolio.positions:
        instrument = position.instrument
        name = next(label for label, cls in INSTRUMENTS.items() if isinstance(instrument, cls))
        strike = None if name == "Underlying" else instrument.strike
        rows.append((name, position.quantity, strike, position.premium))
    frame = pd.DataFrame(rows, columns=["Instrument", "Quantity", "Strike", "Entry price"])
    return frame.astype({"Instrument": "string", "Quantity": float, "Strike": float, "Entry price": float})


def build_portfolio(rows, ticker, expiry):
    portfolio = Portfolio()
    for i, (name, quantity, strike, price) in enumerate(rows.itertuples(index=False, name=None), start=1):
        if pd.isna(name) or pd.isna(quantity) or pd.isna(price) or quantity == 0:
            raise ValueError(f"Row {i} needs an instrument, a nonzero quantity and an entry price.")
        if name == "Underlying":
            instrument = Underlying(ticker)
        else:
            if pd.isna(strike) or strike <= 0:
                raise ValueError(f"Enter a positive strike for the option in row {i}.")
            instrument = INSTRUMENTS[name](strike, expiry)
        portfolio.add(Position(instrument, quantity, price))
    return portfolio


def edit_portfolio(strategy, ticker, spot, expiry):
    reset = st.sidebar.button("Clear positions" if strategy == "Custom" else "Reset example")
    # Streamlit applies edits to the original table on every rerun.
    if reset or st.session_state.get("active_strategy") != strategy:
        st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
        st.session_state.active_strategy = strategy
        st.session_state.starting_rows = portfolio_rows(example_portfolio(strategy, ticker, spot, expiry))

    key = f"positions_{st.session_state.editor_version}"
    columns = {
        "Instrument": st.column_config.SelectboxColumn(options=list(INSTRUMENTS), required=True),
        "Quantity": st.column_config.NumberColumn(default=1.0, required=True),
        "Strike": st.column_config.NumberColumn(min_value=0.0),
        "Entry price": st.column_config.NumberColumn(min_value=0.0, required=True),
    }
    rows = st.data_editor(st.session_state.starting_rows, column_config=columns, num_rows="dynamic", hide_index=True, width="stretch", key=key)
    return build_portfolio(rows, ticker, expiry)
