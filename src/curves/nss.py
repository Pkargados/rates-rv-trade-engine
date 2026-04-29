"""
Nelson-Siegel-Svensson yield model — vectorized implementation.

Federal Reserve convention: parameters are stored in percentage points,
compounding is continuous. This module converts to annual compounding decimal.

NSS formula (continuous, pct):
    y = b0
      + b1 * [(1 - exp(-m/t1)) / (m/t1)]
      + b2 * [(1 - exp(-m/t1)) / (m/t1) - exp(-m/t1)]
      + b3 * [(1 - exp(-m/t2)) / (m/t2) - exp(-m/t2)]

To annual compounding decimal:
    y_annual = exp(y_continuous / 100) - 1
"""
import numpy as np


def nss_yield_continuous(
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    b3: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    m: np.ndarray,
) -> np.ndarray:
    """
    NSS yield in percentage points, continuously compounded (Federal Reserve units).
    All arguments may be scalars or numpy arrays of equal length.
    """
    mt1 = m / t1
    mt2 = m / t2
    exp1 = np.exp(-mt1)
    exp2 = np.exp(-mt2)
    c1 = (1.0 - exp1) / mt1
    c2 = c1 - exp1
    c3 = (1.0 - exp2) / mt2 - exp2
    return b0 + b1 * c1 + b2 * c2 + b3 * c3


def nss_yield_annual(
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    b3: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    m: np.ndarray,
) -> np.ndarray:
    """
    NSS yield as annual compounding decimal.

    Converts from the Federal Reserve's continuous-compounding percent format:
        y_annual = exp(y_cont / 100) - 1

    This is what should be used for bond pricing P = 1 / (1 + y_annual)^m.
    """
    y_cont = nss_yield_continuous(b0, b1, b2, b3, t1, t2, m)
    return np.exp(y_cont / 100.0) - 1.0
