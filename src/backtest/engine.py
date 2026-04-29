"""
Vectorized P&L engine for a DV01-neutral steepener.

Key design:
    The portfolio return each week is a weighted combination of component returns.
    Because all weights use LAGGED values (set the previous period), the weekly
    multiplier is a pure function of pre-determined values — no path dependency
    in the weights themselves, only in the compounding.

    Weekly gross return:
        R_t = w_cash * (1 + r_cash) + w_10 * (1 + r_10) + w_2 * (1 + r_2)

    where:
        w_cash = 1 + (2*Lw10 - 1) / margin     (residual cash fraction)
        w_10   = -Lw10 / margin                  (short 10y fraction, negative)
        w_2    = (1 - Lw10) / margin             (long 2y fraction, positive)

    Weights sum to 1 by construction (verified algebraically).
    Capital_t = initial * cumprod(R_0 ... R_t).

    This replaces the original row-by-row for-loop with O(N) vectorized operations.
"""
import numpy as np
import pandas as pd

from .costs import transaction_costs, repo_funding_cost, apply_costs


def compute_portfolio_weights(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add hedge ratio, gross notional, and 10y weight columns.

    hr    = dd10 / dd2                  — DV01-neutral hedge ratio
    gross = p10 + hr * p2               — combined gross notional per unit of 10y face
    w10   = p10 / gross                 — fraction of gross in the 10y leg
    Lw10  = w10.shift(1)                — lagged weight (determines current period's sizing)
    """
    df = df.copy()
    df["hr"] = df["dd10"] / df["dd2"]
    df["gross"] = df["p10"] + df["hr"] * df["p2"]
    df["w10"] = df["p10"] / df["gross"]
    df["Lw10"] = df["w10"].shift(1)
    df["Lhr"] = df["hr"].shift(1)
    return df


def run_steepener(
    df: pd.DataFrame,
    margin: float,
    initial: float = 1_000_000,
) -> pd.Series:
    """
    Compute cumulative capital for a DV01-neutral steepener.

    Strategy:
        Short 10y: asset10 = -capital * Lw10 / margin        (negative position)
        Long  2y:  asset2  =  capital * (1 - Lw10) / margin  (positive position)
        Cash:      cash    =  capital - asset10 - asset2

    Bond returns use current NSS params at rolled-down maturity (p_rd / Lp).
    This matches the original implementation and captures both curve shift and rolldown.

    Args:
        df:      yield curve DataFrame with Lw10, Ly7d, dayslast, p2rd, p10rd, Lp2, Lp10
        margin:  margin requirement (0.02 = 2%, 0.10 = 10%)
        initial: starting capital in dollars

    Returns:
        pd.Series of capital values indexed by date
    """
    Lw10 = df["Lw10"].values
    Ly7d = df["Ly7d"].values
    dayslast = df["dayslast"].values.astype(float)
    p2rd = df["p2rd"].values
    p10rd = df["p10rd"].values
    Lp2 = df["Lp2"].values
    Lp10 = df["Lp10"].values

    # --- Position weights as fractions of capital ---
    w_cash = 1.0 + (2.0 * Lw10 - 1.0) / margin
    w_10 = -Lw10 / margin           # short 10y → negative weight
    w_2 = (1.0 - Lw10) / margin    # long  2y  → positive weight
    # Note: w_cash + w_10 + w_2 = 1 algebraically

    # --- Component period returns ---
    r_cash = (1.0 + Ly7d) ** (dayslast / 365.0) - 1.0
    r_10 = np.where(Lp10 > 0, p10rd / Lp10 - 1.0, 0.0)
    r_2 = np.where(Lp2 > 0, p2rd / Lp2 - 1.0, 0.0)

    # --- Portfolio gross return multiplier ---
    gross_return = 1.0 + w_cash * r_cash + w_10 * r_10 + w_2 * r_2

    # First observation has no valid lag — set return to 1 (no change)
    gross_return[0] = 1.0

    capital = pd.Series(
        initial * np.cumprod(gross_return),
        index=df.index,
        name=f"capital_m{int(margin * 100):02d}pct",
    )
    return capital


def run_steepener_with_deleveraging(
    df: pd.DataFrame,
    margin: float,
    initial: float = 1_000_000,
    dd_threshold: float = -0.20,
    scale_dd: float = 0.50,
    scale_funding: float = 0.70,
    funding_stressed: np.ndarray | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Run a steepener with two dynamic deleveraging triggers.

    At each period t, scaling_t is determined from the LAGGED state (capital_{t-1}
    and rolling peak through t-1), so it is predetermined — no look-ahead bias.

    Triggers (both can fire simultaneously; combined rule = min of active scales):
        A. Drawdown-based:   if (capital_{t-1} / peak_{t-1}) - 1 < dd_threshold
                             → scale by scale_dd  (e.g. 0.50 = halve gross exposure)
        B. Funding-based:    if funding_stressed[t] == True
                             → scale by scale_funding (e.g. 0.70 = reduce by 30%)

    Scaling is applied uniformly to both legs:
        asset10 *= scaling_t
        asset2  *= scaling_t
        cash adjusts to absorb freed-up capital
    This preserves DV01 neutrality: net DV01 = 0 × scaling_t = 0.

    Path dependency requires a Python loop (~2,100 iterations; negligible runtime).

    Args:
        df:               yield curve DataFrame (output of compute_portfolio_weights)
        margin:           margin level (0.10 = 10%, 0.02 = 2%)
        initial:          starting capital in dollars
        dd_threshold:     drawdown threshold to trigger scale_dd (negative, default -0.20)
        scale_dd:         leverage multiplier when drawdown trigger fires (default 0.50)
        scale_funding:    leverage multiplier when funding stress trigger fires (default 0.70)
        funding_stressed: boolean array aligned to df.index (True = stressed week)
                          if None, only the drawdown trigger is active

    Returns:
        capital:            cumulative capital series
        scaling:            leverage scale factor applied each week ∈ (0, 1]
        effective_leverage: gross leverage multiple = scaling / margin
    """
    n = len(df)

    Lw10     = df["Lw10"].values
    Ly7d     = df["Ly7d"].values
    dayslast = df["dayslast"].values.astype(float)
    p2rd     = df["p2rd"].values
    p10rd    = df["p10rd"].values
    Lp2      = df["Lp2"].values
    Lp10     = df["Lp10"].values

    if funding_stressed is None:
        funding_stressed = np.zeros(n, dtype=bool)

    r_cash = (1.0 + Ly7d) ** (dayslast / 365.0) - 1.0
    r_10   = np.where(Lp10 > 0, p10rd / Lp10 - 1.0, 0.0)
    r_2    = np.where(Lp2  > 0, p2rd  / Lp2  - 1.0, 0.0)

    capital = np.empty(n)
    capital[0] = initial
    scaling  = np.ones(n)
    peak     = initial

    for t in range(1, n):
        # --- Scaling determined from lagged state (no look-ahead) ---
        dd = capital[t - 1] / peak - 1.0
        s  = 1.0
        if dd < dd_threshold:
            s = min(s, scale_dd)
        if funding_stressed[t]:
            s = min(s, scale_funding)
        scaling[t] = s

        # --- Scaled weights (still sum to 1 algebraically) ---
        w_cash = 1.0 + (2.0 * Lw10[t] - 1.0) / margin * s
        w_10   = -Lw10[t] / margin * s
        w_2    = (1.0 - Lw10[t]) / margin * s

        r_t = w_cash * r_cash[t] + w_10 * r_10[t] + w_2 * r_2[t]
        capital[t] = capital[t - 1] * (1.0 + r_t)

        if capital[t] > peak:
            peak = capital[t]

    capital_s = pd.Series(
        capital, index=df.index, name=f"capital_delev_m{int(margin * 100):02d}pct"
    )
    scaling_s = pd.Series(scaling, index=df.index, name="scaling")
    eff_lev_s = pd.Series(scaling / margin, index=df.index, name="effective_leverage")

    return capital_s, scaling_s, eff_lev_s


def run_steepener_with_costs(
    df: pd.DataFrame,
    margin: float,
    initial: float = 1_000_000,
    tc_bps: float = 0.0,
    repo_spread_bps: float = 0.0,
) -> tuple[pd.Series, pd.Series]:
    """
    Compute capital evolution with optional transaction costs and repo drag.

    This is a thin wrapper around run_steepener() that applies costs as a
    compounded multiplicative drag (first-order approximation). The gross
    capital series is returned alongside the net series.

    Args:
        df:               yield curve DataFrame (output of compute_portfolio_weights)
        margin:           margin level (0.02 = 2%, 0.10 = 10%)
        initial:          starting capital in dollars
        tc_bps:           one-way transaction cost per leg in basis points
                          (0.25bps is a realistic minimum for on-the-run Treasuries)
        repo_spread_bps:  repo funding spread over the short rate on the long leg
                          (5–25bps is a realistic range outside of stressed markets)

    Returns:
        (capital_gross, capital_net)
        capital_gross: no-cost capital (same as run_steepener output)
        capital_net:   after transaction costs and repo drag

    Economic interpretation of cost levels at 2% margin (50x leverage):
        0.25bps TC → ≈ (0.25bps × 2 legs × 52 weeks) / 2% = 13% p.a. drag
        10bps repo spread → ≈ 10bps × 50% of notional / 2% = 2.5% p.a. drag
    """
    capital_gross = run_steepener(df, margin, initial)

    if tc_bps == 0.0 and repo_spread_bps == 0.0:
        return capital_gross, capital_gross.rename(f"{capital_gross.name}_net")

    tc = transaction_costs(capital_gross, df, margin, tc_bps)
    repo = repo_funding_cost(capital_gross, df, margin, repo_spread_bps)
    capital_net = apply_costs(capital_gross, tc, repo)

    return capital_gross, capital_net
