"""Call the compiled C++ functions from Python."""

import ctypes
from pathlib import Path

import numpy as np


library = ctypes.CDLL(str(Path(__file__).with_name("libfunctions.dylib")))
double_pointer = ctypes.POINTER(ctypes.c_double)
library.rolling_volatility.argtypes = (double_pointer, ctypes.c_int, ctypes.c_int, double_pointer)
library.rolling_volatility.restype = ctypes.c_int
library.rolling_semivolatility.argtypes = (double_pointer, ctypes.c_int, ctypes.c_int, ctypes.c_int, double_pointer)
library.rolling_semivolatility.restype = ctypes.c_int
library.rolling_correlation.argtypes = (double_pointer, double_pointer, ctypes.c_int, ctypes.c_int, double_pointer)
library.rolling_correlation.restype = ctypes.c_int


def rolling_volatility(returns, window):
    returns = np.ascontiguousarray(returns, dtype=np.float64)
    output = np.empty(len(returns) - window + 1, dtype=np.float64)
    output_length = library.rolling_volatility(returns.ctypes.data_as(double_pointer), len(returns), window, output.ctypes.data_as(double_pointer))
    return output[:output_length]


def rolling_semivolatility(returns, window, direction):
    returns = np.ascontiguousarray(returns, dtype=np.float64)
    positive = 1 if direction == "positive" else 0
    output = np.empty(len(returns) - window + 1, dtype=np.float64)
    output_length = library.rolling_semivolatility(returns.ctypes.data_as(double_pointer), len(returns), window, positive, output.ctypes.data_as(double_pointer))
    return output[:output_length]


def rolling_correlation(first_returns, second_returns, window):
    first_returns = np.ascontiguousarray(first_returns, dtype=np.float64)
    second_returns = np.ascontiguousarray(second_returns, dtype=np.float64)
    output = np.empty(len(first_returns) - window + 1, dtype=np.float64)
    output_length = library.rolling_correlation(first_returns.ctypes.data_as(double_pointer), second_returns.ctypes.data_as(double_pointer), len(first_returns), window, output.ctypes.data_as(double_pointer))
    return output[:output_length]
