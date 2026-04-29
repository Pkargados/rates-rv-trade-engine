"""
Yield curve construction from Federal Reserve NSS parameters.

Pipeline:
    load_nss_parameters  →  resample_weekly  →  add_maturities  →  build_yield_curve

All yield computations are vectorized using numpy arrays.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .nss import nss_yield_annual


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_nss_parameters(
    path: Path,
    start: str = "1983-12-30",
    end: str = "2024-09-30",
) -> pd.DataFrame:
    """
    Load and clean the Federal Reserve NSS parameter CSV.

    The file has 9 header/metadata rows before the column headers.
    Only rows with complete NSS parameters are retained.
    """
    df = pd.read_csv(path, low_memory=False, skiprows=9)
    df = df.rename(columns={"Date": "DATE"})
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df.dropna(subset=["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"])
    mask = (df["DATE"] >= start) & (df["DATE"] <= end)
    df = df.loc[mask].sort_values("DATE").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

def resample_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample daily NSS parameters to weekly (Friday close, last observation).

    Weekly resampling reduces noise from daily parameter revisions and aligns
    with standard fixed income weekly rebalancing conventions.
    """
    df = df.set_index("DATE")
    df = df.resample("W-Fri").last().dropna(
        subset=["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
    )
    df.index.name = "date"
    return df


# ---------------------------------------------------------------------------
# Maturity construction
# ---------------------------------------------------------------------------

def _days_to_maturity(ref_date: pd.Timestamp, years: int) -> float:
    """
    Exact calendar-day maturity in years, anchored to avoid Feb-29 overflow.

    DateOffset(years=N) applied to Feb-29 would raise or roll to Mar-1 depending
    on the target year. We anchor to Feb-28 for consistency.
    """
    anchor = (
        ref_date
        if not (ref_date.month == 2 and ref_date.day == 29)
        else ref_date.replace(day=28)
    )
    return (anchor + pd.offsets.DateOffset(years=years) - ref_date).days / 365.0


def add_maturities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add constant-maturity and rolldown-maturity columns.

    Columns added:
        m2, m10        — exact maturity in years from each observation date
        dayslast       — calendar days since previous observation (≈7, occasionally 14)
        daysnext       — calendar days to next observation (used for y7d maturity)
        m2rd, m10rd    — rolldown maturities = m - dayslast/365
    """
    df = df.copy()

    dates = df.index.to_list()
    df["m2"] = [_days_to_maturity(d, 2) for d in dates]
    df["m10"] = [_days_to_maturity(d, 10) for d in dates]

    # Days between consecutive observations
    date_series = pd.Series(df.index, index=df.index)
    df["dayslast"] = date_series.diff().dt.days.fillna(0).astype(int)
    df["daysnext"] = df["dayslast"].shift(-1).fillna(7).astype(int)

    # Rolldown: maturity at next observation if the bond ages by dayslast days
    df["m2rd"] = df["m2"] - df["dayslast"] / 365.0
    df["m10rd"] = df["m10"] - df["dayslast"] / 365.0

    return df


# ---------------------------------------------------------------------------
# Yield curve construction
# ---------------------------------------------------------------------------

def add_5y_maturity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 5y maturity and rolldown-maturity columns.

    Call after add_maturities() so dayslast is already present.

    Columns added:
        m5     — exact maturity in years for the 5y point
        m5rd   — rolldown maturity (m5 − dayslast/365)
    """
    df = df.copy()
    dates = df.index.to_list()
    df["m5"] = [_days_to_maturity(d, 5) for d in dates]
    df["m5rd"] = df["m5"] - df["dayslast"] / 365.0
    return df


def add_5y_yields(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 5y spot, rolldown, and lagged yield columns.

    Call after build_yield_curve() so lagged NSS params (LBETA*/LTAU*) exist.

    Columns added:
        y5       — 5y spot yield (current NSS params)
        y5rd     — 5y rolldown yield (current params, shorter maturity)
        y5rd_L   — 5y rolldown yield at lagged NSS params (for attribution)
        Ly5      — lagged y5
        Lm5      — lagged m5
    """
    df = df.copy()

    b0 = df["BETA0"].values
    b1 = df["BETA1"].values
    b2 = df["BETA2"].values
    b3 = df["BETA3"].values
    t1 = df["TAU1"].values
    t2 = df["TAU2"].values

    df["y5"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, df["m5"].values)
    df["y5rd"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, df["m5rd"].values)
    df["y5_ref"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, np.full(len(df), 5.0))

    lb0 = df["LBETA0"].values
    lb1 = df["LBETA1"].values
    lb2 = df["LBETA2"].values
    lb3 = df["LBETA3"].values
    lt1 = df["LTAU1"].values
    lt2 = df["LTAU2"].values

    df["y5rd_L"] = nss_yield_annual(lb0, lb1, lb2, lb3, lt1, lt2, df["m5rd"].values)
    df["Ly5"] = df["y5"].shift(1)
    df["Lm5"] = df["m5"].shift(1)

    return df


def build_yield_curve(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all yields needed for pricing, attribution, and risk.

    Adds the following columns (all vectorized, no row-wise apply):

    Spot yields:
        y2, y10        — annual yields at current constant maturities
        Ly2, Ly10      — lagged spot yields (previous week)

    Rolldown yields:
        y2rd, y10rd    — yields at m2rd/m10rd using CURRENT NSS params
                         (used in the P&L engine: captures both rolldown and curve shift)
        y2rd_L, y10rd_L — yields at m2rd/m10rd using LAGGED NSS params
                         (used in attribution: isolates pure time/rolldown effect)

    Short rate:
        y7d            — 1-week zero rate (cash reinvestment rate)
        Ly7d           — lagged y7d

    Lagged NSS params (LBETA0..LTAU2) are retained for auditability.
    """
    df = df.copy()

    b0 = df["BETA0"].values
    b1 = df["BETA1"].values
    b2 = df["BETA2"].values
    b3 = df["BETA3"].values
    t1 = df["TAU1"].values
    t2 = df["TAU2"].values

    # --- Spot yields ---
    df["y2"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, df["m2"].values)
    df["y10"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, df["m10"].values)

    # Fixed-maturity reference yields: used only for dy2/dy10 in attribution.
    # y2/y10 are evaluated at the aging maturity m2(t)/m10(t) which shrinks each week.
    # diff() on aging yields conflates curve shift with rolldown-in-yield; diff() on
    # these fixed-maturity yields gives the pure curve shift.
    n = len(df)
    df["y2_ref"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, np.full(n, 2.0))
    df["y10_ref"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, np.full(n, 10.0))

    # --- Rolldown yields (current params) ---
    df["y2rd"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, df["m2rd"].values)
    df["y10rd"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, df["m10rd"].values)

    # --- Lagged NSS parameters (used for attribution rolldown) ---
    for col in ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]:
        df[f"L{col}"] = df[col].shift(1)

    lb0 = df["LBETA0"].values
    lb1 = df["LBETA1"].values
    lb2 = df["LBETA2"].values
    lb3 = df["LBETA3"].values
    lt1 = df["LTAU1"].values
    lt2 = df["LTAU2"].values

    # --- Rolldown yields (lagged params) — pure time effect ---
    df["y2rd_L"] = nss_yield_annual(lb0, lb1, lb2, lb3, lt1, lt2, df["m2rd"].values)
    df["y10rd_L"] = nss_yield_annual(lb0, lb1, lb2, lb3, lt1, lt2, df["m10rd"].values)

    # --- 1-week zero rate (for cash leg) ---
    m7d = df["daysnext"].values / 365.0
    df["y7d"] = nss_yield_annual(b0, b1, b2, b3, t1, t2, m7d)

    # --- Lagged yields ---
    df["Ly2"] = df["y2"].shift(1)
    df["Ly10"] = df["y10"].shift(1)
    df["Ly7d"] = df["y7d"].shift(1)

    return df
