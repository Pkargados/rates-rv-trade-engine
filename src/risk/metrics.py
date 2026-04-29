"""
Risk metrics for a DV01-neutral steepener.

Functions here are intentionally stateless: they take arrays and return arrays.
The Steepener2s10s class calls these to produce time-series risk outputs.
"""
import numpy as np
import pandas as pd


def hedge_ratio(dd10: np.ndarray, dd2: np.ndarray) -> np.ndarray:
    """
    DV01-neutral hedge ratio: units of 2y held per unit of 10y shorted.

        hr = DD10 / DD2

    hr ≈ 5 in a typical environment (10y dollar duration ≈ 5× 2y dollar duration).
    Rebalancing to this ratio weekly ensures the portfolio has near-zero net DV01.
    """
    return dd10 / dd2


def net_dollar_gamma(
    hr: np.ndarray,
    dc2: np.ndarray,
    dc10: np.ndarray,
    notional: np.ndarray,
) -> np.ndarray:
    """
    Net dollar convexity of a DV01-neutral steepener.

    Position: long `hr` units of 2y (positive gamma), short 1 unit of 10y (negative gamma).

    net_gamma = 0.5 * (hr * dc2 - dc10) * notional

    Sign convention:
        > 0  — long convexity: large yield moves in either direction generate profit
        < 0  — short convexity: large yield moves in either direction generate loss

    The steepener is structurally SHORT convexity because:
        dc10 >> hr * dc2  (10y convexity dominates even after DV01 weighting)

    This is the corrected formula. The original code had:
        sgamma10 = (-dc2*hr - dc10)  ← WRONG: treats long 2y as short convexity
    The correct formula has a positive sign on the long leg (dc2) and negative on the short (dc10).
    """
    return 0.5 * (hr * dc2 - dc10) * notional


def gamma_pnl_shock(gamma: np.ndarray, dy: float) -> np.ndarray:
    """
    Expected dollar P&L from convexity for a given parallel yield shock dy (decimal).

    P&L ≈ gamma * dy^2

    At 10bps shock: gamma_pnl = gamma * (0.001)^2
    """
    return gamma * dy ** 2


def dv01_series(
    pos2: np.ndarray,
    pos10: np.ndarray,
    dd2: np.ndarray,
    dd10: np.ndarray,
) -> np.ndarray:
    """
    Net DV01 of the portfolio in dollars per 1bp.

    DV01 = (pos2 * dd2 + pos10 * dd10) / 10_000

    For a DV01-neutral steepener, this should be near zero by construction.
    Deviations arise from: (1) lag in hedge ratio, (2) discrete weekly rebalancing.
    """
    return (pos2 * dd2 + pos10 * dd10) / 10_000.0
