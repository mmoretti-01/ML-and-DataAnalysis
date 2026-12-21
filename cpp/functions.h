#pragma once

// Writes rolling sample standard deviations to output and returns the number written.
// Assumes length >= window and window >= 2.
extern "C" int rolling_volatility(const double* returns, int length, int window, double* output);

// positive = 1 calculates upside semivolatility; positive = 0 calculates downside semivolatility.
// Assumes length >= window and window >= 1.
extern "C" int rolling_semivolatility(const double* returns, int length, int window, int positive, double* output);

// Writes rolling Pearson correlations for paired returns and returns the number written.
// Assumes both inputs have length items, length >= window, and window >= 2.
extern "C" int rolling_correlation(const double* first_returns, const double* second_returns, int length, int window, double* output);
