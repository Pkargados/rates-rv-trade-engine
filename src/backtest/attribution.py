"""
Return attribution for a DV01-neutral steepener.

Exact decomposition (residual = 0 by construction):
    total_ret = yield_change_ret + rolldown_ret + cash_ret

    yield_change_ret:  Exact price change due to yield curve movement.
                       = pos × (p_rd_current - p_rd_lagged) / Lp
                       Uses actual prices at the rolled maturity under current vs. lagged
                       NSS params. No Taylor approximation; reconciles exactly.

    rolldown_ret:      Price gain from bond aging by Δt, yield curve fixed.
                       = pos × (p_rd_lagged / Lp - 1)
                       Uses lagged NSS params so yield curve movement is excluded.

    cash_ret:          Interest on the cash/margin balance at the 1-week NSS zero rate.

Taylor approximation columns (informational — do not sum to total_ret):
    spread_ret:        First-order DV01 approximation.  -DD × Δy × position.
    convexity_ret:     Second-order convexity correction. 0.5 × DC × Δy² × position.
    taylor_error:      yield_change_ret - spread_ret - convexity_ret.
                       The approximation error from using a linear+quadratic Taylor
                       expansion instead of exact prices. Primarily driven by the secular
                       change in duration as rates evolve: lagged DD consistently understates
                       current DD during rate declines (and overstates during hikes).

    pure_carry_ret:    Informational carry estimate. yield × Δt per leg + cash_ret.
                       Not part of the exact decomposition.

Bug fixes vs. original code:
    1. Residual was -70% of total P&L (Taylor error accumulation over 40 years, not a
       formula error). Fixed by switching yield_change_ret to exact prices.
    2. convexity_ret: long 2y correctly contributes POSITIVE convexity (original had
       both legs negative).
    3. rolldown_ret: uses p_rd_L / Lp (lagged params, consistent denominator).
       Original used p_rd / p (current params in denominator), which contaminated the
       time term with the curve shift.
"""
import numpy as np
import pandas as pd


def compute_attribution(
    df: pd.DataFrame,
    capital: pd.Series,
    margin: float,
) -> pd.DataFrame:
    """
    Decompose steepener P&L into economically interpretable components.

    Args:
        df:      fully built yield curve DataFrame (output of compute_portfolio_weights)
        capital: capital time series from run_steepener
        margin:  margin level used in the backtest

    Returns:
        DataFrame indexed by date with columns:
            total_ret        — actual dollar P&L per period
            yield_change_ret — exact yield-curve-movement effect (reconciles)
            rolldown_ret     — exact bond-aging effect at fixed yield curve
            cash_ret         — interest on cash balance
            pure_carry_ret   — informational carry estimate
            spread_ret       — Taylor: -DD × Δy (informational)
            convexity_ret    — Taylor: 0.5 × DC × Δy² (informational)
            taylor_error     — yield_change_ret - spread_ret - convexity_ret
            residual         — total_ret - yield_change_ret - rolldown_ret - cash_ret ≈ 0
    """
    cap = capital.values
    Lcap = np.empty_like(cap)
    Lcap[0] = cap[0]
    Lcap[1:] = cap[:-1]

    Lw10 = df["Lw10"].values

    pos10 = -Lcap * Lw10 / margin
    pos2 = Lcap * (1.0 - Lw10) / margin
    Lcash = Lcap * (1.0 + (2.0 * Lw10 - 1.0) / margin)

    pos10[0] = 0.0
    pos2[0] = 0.0
    Lcash[0] = 0.0

    Lp2   = df["Lp2"].values
    Lp10  = df["Lp10"].values
    p2rd  = df["p2rd"].values
    p10rd = df["p10rd"].values
    p2rd_L  = df["p2rd_L"].values
    p10rd_L = df["p10rd_L"].values

    # --- 1. Exact yield-change return ---
    # Price change from yield curve shift, at the rolled maturity.
    # (p_rd_current - p_rd_lagged) / Lp isolates yield movement from bond aging.
    # Reconciles exactly: yield_change_ret + rolldown_ret + cash_ret = total_ret.
    yc_2  = pos2  * np.where(Lp2  > 0, (p2rd  - p2rd_L)  / Lp2,  0.0)
    yc_10 = pos10 * np.where(Lp10 > 0, (p10rd - p10rd_L) / Lp10, 0.0)
    yield_change_ret = yc_2 + yc_10

    # --- 2. Rolldown return ---
    roll_2  = pos2  * np.where(Lp2  > 0, p2rd_L  / Lp2  - 1.0, 0.0)
    roll_10 = pos10 * np.where(Lp10 > 0, p10rd_L / Lp10 - 1.0, 0.0)
    rolldown_ret = roll_2 + roll_10

    # --- 3. Cash return ---
    Ly7d = df["Ly7d"].fillna(0.0).values
    dayslast = df["dayslast"].values.astype(float)
    cash_ret = Lcash * ((1.0 + Ly7d) ** (dayslast / 365.0) - 1.0)

    # --- 4. Taylor approximation columns (informational) ---
    Ldd2  = df["Ldd2"].values;  Ldd10  = df["Ldd10"].values
    Ldc2  = df["Ldc2"].values;  Ldc10  = df["Ldc10"].values
    dy2   = df["dy2"].fillna(0.0).values
    dy10  = df["dy10"].fillna(0.0).values

    spread_ret = -pos2 * Ldd2 * dy2 - pos10 * Ldd10 * dy10
    convexity_ret = 0.5 * pos2 * Ldc2 * dy2**2 + 0.5 * pos10 * Ldc10 * dy10**2
    taylor_error = yield_change_ret - spread_ret - convexity_ret

    # --- 5. Pure carry (informational) ---
    Ly2  = df["Ly2"].fillna(0.0).values
    Ly10 = df["Ly10"].fillna(0.0).values
    pure_carry_ret = (
        pos2  * Ly2  * dayslast / 365.0
        + pos10 * Ly10 * dayslast / 365.0
        + cash_ret
    )

    # --- 6. Total return and residual ---
    total_ret = np.diff(cap, prepend=cap[0])
    total_ret[0] = 0.0

    # Residual w.r.t. exact decomposition — should be ≈ 0.
    residual = total_ret - yield_change_ret - rolldown_ret - cash_ret

    return pd.DataFrame(
        {
            "total_ret":        total_ret,
            "yield_change_ret": yield_change_ret,
            "rolldown_ret":     rolldown_ret,
            "cash_ret":         cash_ret,
            "pure_carry_ret":   pure_carry_ret,
            "spread_ret":       spread_ret,
            "convexity_ret":    convexity_ret,
            "taylor_error":     taylor_error,
            "residual":         residual,
        },
        index=df.index,
    )
