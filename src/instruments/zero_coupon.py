"""
Zero-coupon bond analytics.

All functions operate on numpy arrays and are fully vectorized.

For a ZC bond with annual compounding yield y and maturity m (in years):
    Price:              P = 1 / (1 + y)^m
    Modified duration:  MD = m / (1 + y)
    Dollar duration:    DD = P * MD  =  P * m / (1 + y)
    Convexity:          C  = m * (m + 1) / (1 + y)^2
    Dollar convexity:   DC = P * C   =  P * m * (m + 1) / (1 + y)^2

DV01 (dollar value of 1bp) per unit face:
    DV01 = DD / 10_000

Note on coupon bonds:
    Real Treasuries pay semi-annual coupons. ZC analytics overstate duration
    for the 10y (~8.5y actual vs 10y ZC). This is documented as a known
    limitation; the module is named zero_coupon to make the assumption explicit.
"""
import numpy as np
import pandas as pd


def price(y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """ZC price per unit face: P = 1 / (1 + y)^m"""
    return 1.0 / (1.0 + y) ** m


def modified_duration(y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Modified duration: MD = m / (1 + y)"""
    return m / (1.0 + y)


def dollar_duration(p: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Dollar modified duration per unit face: DD = P * m / (1 + y)"""
    return p * modified_duration(y, m)


def convexity(y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """ZC convexity: C = m * (m + 1) / (1 + y)^2"""
    return m * (m + 1.0) / (1.0 + y) ** 2


def dollar_convexity(p: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Dollar convexity per unit face: DC = P * m * (m + 1) / (1 + y)^2"""
    return p * convexity(y, m)


def add_prices_and_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all pricing and risk columns to a yield curve DataFrame.

    Requires upstream columns:
        y2, y10, m2, m10          — spot yields and maturities
        y2rd, y10rd, m2rd, m10rd  — rolldown yields (current params) and maturities
        y2rd_L, y10rd_L           — rolldown yields at lagged NSS params

    Columns added:
        Spot:        p2, p10, dd2, dd10, dc2, dc10
        Rolldown:    p2rd, p10rd       (current params — used in P&L engine)
                     p2rd_L, p10rd_L  (lagged params  — used in attribution)
        Lagged:      Lp2, Lp10, Ldd2, Ldd10, Ldc2, Ldc10, Lm2, Lm10
        Yield changes: dy2, dy10
    """
    df = df.copy()

    y2 = df["y2"].values
    y10 = df["y10"].values
    m2 = df["m2"].values
    m10 = df["m10"].values

    # --- Spot prices ---
    df["p2"] = price(y2, m2)
    df["p10"] = price(y10, m10)

    # --- Rolldown prices (current params) — for P&L engine ---
    df["p2rd"] = price(df["y2rd"].values, df["m2rd"].values)
    df["p10rd"] = price(df["y10rd"].values, df["m10rd"].values)

    # --- Rolldown prices (lagged params) — for attribution only ---
    # p(m - Δt, params_{t-1}): price at rolled-down maturity if yield curve unchanged.
    # Dividing by Lp gives the pure rolldown return, independent of yield curve shifts.
    df["p2rd_L"] = price(df["y2rd_L"].values, df["m2rd"].values)
    df["p10rd_L"] = price(df["y10rd_L"].values, df["m10rd"].values)

    # --- Lagged spot prices ---
    df["Lp2"] = df["p2"].shift(1)
    df["Lp10"] = df["p10"].shift(1)

    # --- Dollar durations ---
    df["dd2"] = dollar_duration(df["p2"].values, y2, m2)
    df["dd10"] = dollar_duration(df["p10"].values, y10, m10)
    df["Ldd2"] = df["dd2"].shift(1)
    df["Ldd10"] = df["dd10"].shift(1)

    # --- Dollar convexities ---
    df["dc2"] = dollar_convexity(df["p2"].values, y2, m2)
    df["dc10"] = dollar_convexity(df["p10"].values, y10, m10)
    df["Ldc2"] = df["dc2"].shift(1)
    df["Ldc10"] = df["dc10"].shift(1)

    # --- Lagged maturities (for attribution) ---
    df["Lm2"] = df["m2"].shift(1)
    df["Lm10"] = df["m10"].shift(1)

    # --- Yield changes at fixed reference maturities ---
    # Use y2_ref/y10_ref (fixed 2.0y/10.0y) not y2/y10 (aging maturities).
    # y2.diff() mixes curve shift with rolldown-in-yield; y2_ref.diff() isolates the shift.
    df["dy2"] = df["y2_ref"].diff()
    df["dy10"] = df["y10_ref"].diff()

    return df


def add_5y_prices_and_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 5y pricing and risk columns for the butterfly strategy.

    Call after add_prices_and_risk() so the lagged NSS param columns exist,
    and after add_5y_yields() in construction.py so y5, y5rd, y5rd_L, m5, m5rd exist.

    Columns added:
        p5, p5rd, p5rd_L — spot, rolldown (current params), rolldown (lagged params)
        Lp5              — lagged spot price
        dd5, dc5         — dollar duration, dollar convexity
        Ldd5, Ldc5       — lagged versions
        dy5              — weekly yield change
    """
    df = df.copy()

    y5 = df["y5"].values
    m5 = df["m5"].values

    df["p5"] = price(y5, m5)
    df["p5rd"] = price(df["y5rd"].values, df["m5rd"].values)
    df["p5rd_L"] = price(df["y5rd_L"].values, df["m5rd"].values)
    df["Lp5"] = df["p5"].shift(1)

    df["dd5"] = dollar_duration(df["p5"].values, y5, m5)
    df["dc5"] = dollar_convexity(df["p5"].values, y5, m5)
    df["Ldd5"] = df["dd5"].shift(1)
    df["Ldc5"] = df["dc5"].shift(1)

    df["dy5"] = df["y5_ref"].diff()

    return df
