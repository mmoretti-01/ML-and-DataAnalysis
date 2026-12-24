PYTHON ?= python
CXX ?= clang++
CXXFLAGS ?= -std=c++17 -dynamiclib

.PHONY: help install cpp app stocks crypto fetch-crypto fetch-stocks options

help:
	@echo "Available targets:"
	@echo "  install  Install Python dependencies"
	@echo "  cpp      Build the C++ shared library"
	@echo "  app      Start the Streamlit app"
	@echo "  stocks   Run the stocks entrypoint"
	@echo "  crypto   Run the crypto entrypoint"
	@echo "  fetch-crypto  Create or update the local crypto archive"
	@echo "  fetch-stocks  Create or update the local stock archive"
	@echo "  options  Run the Black-Scholes example"

install:
	$(PYTHON) -m pip install -r requirements.txt

cpp: cpp/libfunctions.dylib

cpp/libfunctions.dylib: cpp/functions.cpp cpp/functions.h
	$(CXX) $(CXXFLAGS) cpp/functions.cpp -o $@

app: cpp
	$(PYTHON) -m streamlit run app/app.py

stocks: cpp
	$(PYTHON) -m entrypoints.main_stocks

crypto: cpp
	$(PYTHON) -m entrypoints.main_crypto

fetch-crypto:
	$(PYTHON) -m data.archive.fetch_crypto

fetch-stocks:
	$(PYTHON) -m data.archive.fetch_stocks

options:
	$(PYTHON) -m entrypoints.main_options
