"""
Carry, rolldown, and spread signals for the 2s10s steepener.

These signals are economically meaningful quantities that already exist inside the
attribution engine. This module exposes them as standalone forward-looking series
so they can be used in signal analysis, threshold-based entry/exit logic, or
regime-conditional performance decomposition.

Signal conventions
------------------
    All signals are expressed as rates (decimal per year) on capital, NOT on face.
    Positive = favorable for the steepener.
    NaN on the first observation (no lagged data available).

Carry vs rolldown distinction
------------------------------
    Carry:    yield earned from holding a bond, independent of price moves.
              For a steepener: (y2 × pos2 + y10 × pos10) × Δt / capital
              Positive even in a flat curve because the DV01-neutral long
              position in 2y is much larger than the short position in 10y.

    Rolldown: price appreciation from bond aging (sliding down the yield curve).
              Isolated using LAGGED NSS params (p_rd_L / Lp - 1), consistent
              with the attribution engine. Positive when the yield curve is
              upward sloping (shorter maturities have lower yields).

    Combined: carry + rolldown is the total "time value" of the trade —
              what the strategy earns if the curve does not move at all.
"""
import numpy as np
import pandas as pd


def carry_signal(df: pd.DataFrame, margin: float) -> pd.Series:
    """
    Annualized net carry rate on capital.

    Net carry = yield earned on long 2y leg − yield paid on short 10y leg.

    Using notional weights:
        carry_rate = [(1 − w10) × y2 + (−w10) × y10] / margin

    The (−w10) sign for the 10y reflects the short position (you pay the
    10y yield on borrowed bonds). Note that for a DV01-neutral steepener
    (1 − w10) ≈ 5 × w10, so the net carry = (5×y2 − y10) / 6 / margin.
    This can be positive even when y2 < y10 because of the leverage asymmetry.

    Args:
        df:     yield curve DataFrame (requires w10, y2, y10)
        margin: margin level (0.02 = 2%, 0.10 = 10%)

    Returns:
        pd.Series of annualized carry on capital (decimal per year)
    """
    w10 = df["w10"]
    carry_rate_on_notional = (1.0 - w10) * df["y2"] - w10 * df["y10"]
    return (carry_rate_on_notional / margin).rename("carry_signal")


def rolldown_signal(df: pd.DataFrame, margin: float) -> pd.Series:
    """
    Annualized expected rolldown return on capital.

    Rolldown = price appreciation from bond aging by one period, holding the
    yield curve fixed at lagged NSS params. Uses p_rd_L / Lp (lagged params,
    consistent with attribution.py).

    Positive when the yield curve is upward sloping (the bond slides to a
    shorter, lower-yielding maturity).

    Args:
        df:     yield curve DataFrame (requires Lp2, Lp10, p2rd_L, p10rd_L, Lw10, dayslast)
        margin: margin level

    Returns:
        pd.Series of annualized rolldown on capital (decimal per year)
    """
    Lp2 = df["Lp2"]
    Lp10 = df["Lp10"]
    p2rd_L = df["p2rd_L"]
    p10rd_L = df["p10rd_L"]
    Lw10 = df["Lw10"]
    dayslast = df["dayslast"]

    # Rolldown return per leg per period (not annualized yet)
    roll_2_period = (1.0 - Lw10) / margin * (p2rd_L / Lp2 - 1.0)
    roll_10_period = (-Lw10 / margin) * (p10rd_L / Lp10 - 1.0)

    # Annualize: × 365/dayslast (exact day-count) rather than ×52 to handle holiday weeks
    days = dayslast.replace(0, 7).astype(float)
    annualize = 365.0 / days

    rolldown = (roll_2_period + roll_10_period) * annualize
    return rolldown.rename("rolldown_signal")


def spread_signal(df: pd.DataFrame) -> pd.Series:
    """
    2s10s yield spread in basis points.

    This is the primary directional signal for the steepener:
        - Positive: normal upward-sloping curve (steepener earns carry)
        - Zero:     flat curve
        - Negative: inverted curve (steepener pays carry)

    The strategy profits when this spread widens (curve steepens).

    Returns:
        pd.Series in basis points (e.g., 100 = 100bps = 1 percentage point)
    """
    return ((df["y10"] - df["y2"]) * 10_000.0).rename("spread_bps")


def richness_rolling_fit(
    df: pd.DataFrame, window: int = 104, max_extrap: float = 5.0
) -> pd.DataFrame:
    """
    Rolling OLS of spread_bps on BETA0, BETA1, BETA2.

    At each time t, estimates OLS on [t-window, t-1] (no look-ahead) and predicts
    out-of-sample at t. Regressors are standardized within each training window for
    numerical stability (BETA2 is occasionally extreme in the Fed NSS dataset).

    No look-ahead: the fit uses only data strictly before t.

    Trading timing: richness_t is computable end-of-day at t; use richness_{t-1}
    to determine position at the start of week t (one-period lag).

    Args:
        df:          yield curve DataFrame (requires y2, y10, BETA0, BETA1, BETA2)
        window:      rolling look-back in weeks (104 = 2 years, 156 = 3 years)
        max_extrap:  if any regressor at t lies more than this many training-window
                     standard deviations from its training mean, set to NaN.
                     Guards against NSS data quality artifacts (e.g. BETA2 = 2374).

    Returns:
        pd.DataFrame with columns:
            spread_fitted   — rolling fitted spread at t (bps)
            richness_signal — out-of-sample residual at t (bps); positive = cheap
            alpha           — rolling intercept (bps)
            b_BETA0         — standardized β on BETA0 (bps per training std)
            b_BETA1         — standardized β on BETA1 (bps per training std)
            b_BETA2         — standardized β on BETA2 (bps per training std)
    """
    spread_bps = (df["y10"] - df["y2"]) * 10_000.0
    n = len(df)

    b0 = df["BETA0"].values
    b1 = df["BETA1"].values
    b2 = df["BETA2"].values
    y  = spread_bps.values

    cols = ["spread_fitted", "richness_signal", "alpha", "b_BETA0", "b_BETA1", "b_BETA2"]
    out  = np.full((n, len(cols)), np.nan)

    for t in range(window, n):
        sl    = slice(t - window, t)
        yt    = y[sl]; x0 = b0[sl]; x1 = b1[sl]; x2 = b2[sl]
        valid = ~(np.isnan(yt) | np.isnan(x0) | np.isnan(x1) | np.isnan(x2))
        if valid.sum() < 5:
            continue

        # Standardize regressors on training window
        m0, s0 = x0[valid].mean(), max(x0[valid].std(), 1e-8)
        m1, s1 = x1[valid].mean(), max(x1[valid].std(), 1e-8)
        m2, s2 = x2[valid].mean(), max(x2[valid].std(), 1e-8)

        if np.isnan(y[t]) or np.isnan(b0[t]) or np.isnan(b1[t]) or np.isnan(b2[t]):
            continue

        # Skip if test point is extreme extrapolation (NSS data quality guard)
        if (abs(b0[t] - m0) / s0 > max_extrap or
                abs(b1[t] - m1) / s1 > max_extrap or
                abs(b2[t] - m2) / s2 > max_extrap):
            continue

        X_tr = np.column_stack([
            np.ones(valid.sum()),
            (x0[valid] - m0) / s0,
            (x1[valid] - m1) / s1,
            (x2[valid] - m2) / s2,
        ])
        coeffs, _, _, _ = np.linalg.lstsq(X_tr, yt[valid], rcond=None)

        x0_t = (b0[t] - m0) / s0
        x1_t = (b1[t] - m1) / s1
        x2_t = (b2[t] - m2) / s2
        fitted_t = coeffs[0] + coeffs[1] * x0_t + coeffs[2] * x1_t + coeffs[3] * x2_t
        out[t]   = [fitted_t, y[t] - fitted_t, coeffs[0], coeffs[1], coeffs[2], coeffs[3]]

    return pd.DataFrame(out, index=df.index, columns=cols)


def richness_signal(df: pd.DataFrame, window: int = 104) -> pd.Series:
    """
    Out-of-sample richness signal from rolling OLS (see richness_rolling_fit).

    Positive = spread is wide relative to what rate level and curve shape imply = cheapness.
    Negative = spread is tight relative to fundamentals = richness.

    Use with one-period lag for live trading (richness_{t-1} → position at t).
    """
    return richness_rolling_fit(df, window)["richness_signal"].rename("richness_signal")


def carry_rolldown_combined(df: pd.DataFrame, margin: float) -> pd.Series:
    """
    Annualized combined carry + rolldown signal on capital.

    This is the total "free lunch" from holding the steepener: what the strategy
    earns per year if the yield curve does not move at all. A positive signal
    means the steepener is self-financing; a negative signal means the curve
    must steepen by at least |signal| p.a. just to break even.

    Args:
        df:     yield curve DataFrame
        margin: margin level

    Returns:
        pd.Series of annualized carry + rolldown on capital (decimal per year)
    """
    return (
        carry_signal(df, margin) + rolldown_signal(df, margin)
    ).rename("carry_rolldown_signal")


def signals_dataframe(df: pd.DataFrame, margin: float, window: int = 104) -> pd.DataFrame:
    """
    Assemble all signals into a single DataFrame, aligned to the weekly index.

    Columns:
        spread_bps            — 2s10s spread (bps)
        carry_signal          — annualized carry on capital (decimal)
        rolldown_signal       — annualized rolldown on capital (decimal)
        carry_rolldown_signal — combined (decimal)
        richness_signal       — rolling OLS residual vs BETA0/BETA1/BETA2 (bps, out-of-sample)

    Args:
        df:     fully built yield curve DataFrame
        margin: margin level
        window: rolling OLS look-back window in weeks (default 104 = 2 years)

    Returns:
        pd.DataFrame indexed by date
    """
    return pd.concat(
        [
            spread_signal(df),
            carry_signal(df, margin),
            rolldown_signal(df, margin),
            carry_rolldown_combined(df, margin),
            richness_signal(df, window),
        ],
        axis=1,
    )


def carry_estimate(df: pd.DataFrame, margin: float) -> pd.Series:
    return carry_signal(df, margin).rename("carry_estimate")


def rolldown_estimate(df: pd.DataFrame, margin: float) -> pd.Series:
    return rolldown_signal(df, margin).rename("rolldown_estimate")
