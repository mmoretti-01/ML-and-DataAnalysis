# Options modules

- `black_scholes.py` contains Black–Scholes pricing and implied-volatility functions.
- `kou/estimation.py` estimates Kou parameters from underlying log returns, either once or over rolling windows.
- `kou/pricing.py` calculates European Kou call and put values with the deterministic Hh series, using Fourier integration when extreme jump parameters make the series unstable.
- `heston/parameters.py` defines the parameters used by the Heston model; its pricing functions will live in the same model folder.
- Model parameter estimation and pricing stay in their model folders. General ML training and walk-forward evaluation stay in `ml/`.
