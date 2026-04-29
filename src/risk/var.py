"""
Historical Value at Risk (VaR), Expected Shortfall (ES), and stress scenarios.

All risk measures use the empirical (historical simulation) method — no
distributional assumptions. This is appropriate for a 40-year backtest with
fat-tailed rate movements.

VaR / ES semantics
------------------
    VaR(99%) = the loss that is exceeded only 1% of the time.
    ES(99%)  = the expected loss given that we are in the worst 1% of outcomes.
    ES ≤ VaR always (ES is a more conservative, coherent risk measure).
    Both are returned as NEGATIVE numbers (loss convention).

Stress scenarios
----------------
Instantaneous P&L under user-defined yield shocks, using a second-order
(duration + convexity) approximation. Applied to the most recent portfolio
snapshot. This is NOT the same as historical VaR — scenarios are forward-looking
hypotheticals, not drawn from the historical distribution.
"""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Empirical VaR / ES
# ---------------------------------------------------------------------------


def historical_var(pnl: pd.Series, confidence: float = 0.99) -> float:
    """
    Empirical VaR at the given confidence level.

    Returns a negative dollar amount. E.g., -15_000 means: with 99% probability,
    weekly P&L exceeds -$15,000 (i.e., the loss is at most $15,000).

    Args:
        pnl:        period P&L series (dollar values, losses negative)
        confidence: VaR confidence level (default 0.99 = 99%)
    """
    return float(np.percentile(pnl.dropna(), (1.0 - confidence) * 100.0))


def historical_es(pnl: pd.Series, confidence: float = 0.99) -> float:
    """
    Empirical Expected Shortfall (CVaR) at the given confidence level.

    Returns a negative dollar amount. ES is the mean of the tail losses beyond
    the VaR threshold. Always more conservative than VaR (ES ≤ VaR).

    Args:
        pnl:        period P&L series
        confidence: confidence level (default 0.99)
    """
    var = historical_var(pnl, confidence)
    tail = pnl[pnl <= var]
    return float(tail.mean()) if len(tail) > 0 else float("nan")


def rolling_var(
    pnl: pd.Series,
    window: int = 52,
    confidence: float = 0.99,
) -> pd.Series:
    """
    Rolling historical VaR over a backward-looking window.

    Useful for detecting when tail risk was elevated (e.g., 1994, 2008, 2022).

    Args:
        pnl:        period P&L series
        window:     lookback window in periods (default 52 = 1 year)
        confidence: VaR confidence level

    Returns:
        pd.Series of rolling VaR (negative = loss)
    """
    return pnl.rolling(window).quantile(1.0 - confidence).rename("rolling_var")


def var_summary(
    pnl: pd.Series,
    capital: pd.Series,
    confidence: float = 0.99,
) -> pd.Series:
    """
    Full VaR / ES summary table.

    Returns dollar and % of capital metrics for display.

    Args:
        pnl:        weekly dollar P&L series
        capital:    capital series (for normalisation)
        confidence: confidence level

    Returns:
        pd.Series with human-readable string values
    """
    var_dollar = historical_var(pnl, confidence)
    es_dollar = historical_es(pnl, confidence)

    avg_cap = capital.mean()
    var_pct = var_dollar / avg_cap * 100.0
    es_pct = es_dollar / avg_cap * 100.0

    worst_week = float(pnl.min())
    best_week = float(pnl.max())

    label = f"{int(confidence * 100)}%"
    return pd.Series(
        {
            f"VaR ({label}) — weekly $": f"${var_dollar:,.0f}",
            f"VaR ({label}) — % capital": f"{var_pct:.2f}%",
            f"ES  ({label}) — weekly $": f"${es_dollar:,.0f}",
            f"ES  ({label}) — % capital": f"{es_pct:.2f}%",
            "Worst week $": f"${worst_week:,.0f}",
            "Best week $": f"${best_week:,.0f}",
        },
        name="risk_metrics",
    )


# ---------------------------------------------------------------------------
# Annualized convexity drag
# ---------------------------------------------------------------------------


def annualized_convexity_drag(
    gamma: pd.Series,
    df: pd.DataFrame,
    vol_window: int = 52,
) -> pd.Series:
    """
    Annualized convexity drag through time.

    For a position with net dollar convexity γ_t and yield vol σ_t:
        annual_cx_drag_t = γ_t × σ_annual_t²

    where σ_annual is the annualized standard deviation of parallel rate moves,
    proxied by the rolling vol of (dy2 + dy10) / 2.

    The steepener has γ < 0, so this series will be ≤ 0 (a cost).
    It quantifies "how many dollars per year does the strategy give away to
    option sellers" simply from being short convexity.

    Args:
        gamma:      net dollar gamma series (from Steepener2s10s.gamma)
        df:         yield curve DataFrame (requires dy2, dy10)
        vol_window: rolling window for realized vol (default 52 weeks)

    Returns:
        pd.Series of annualized dollar convexity drag (≤ 0 for the steepener)
    """
    # Parallel yield move proxy: arithmetic mean of the two rate changes
    parallel_dy = (df["dy2"] + df["dy10"]) / 2.0
    weekly_var = parallel_dy.rolling(vol_window).var()
    annual_var = weekly_var * 52.0  # scale to annualized variance

    # gamma × σ²: negative for short-convexity positions
    drag = gamma * annual_var
    return drag.rename("convexity_drag_annual")


def gamma_normalized(gamma: pd.Series, capital: pd.Series) -> pd.Series:
    """
    Net dollar gamma as a fraction of current capital (gamma per dollar of AUM).

    A dimensionless risk measure:
        gamma_pct = dollar_gamma / capital

    For the steepener this is typically in the range [-0.5, -2.0] at 10% margin,
    and 5× larger at 2% margin. A value of -0.5 means a 10bp parallel shock
    causes a P&L of ≈ -0.5 × (0.001)² × capital = -$0.50 per $1M of capital.

    Args:
        gamma:   net dollar gamma series
        capital: capital series (same index)

    Returns:
        pd.Series (dimensionless, negative = short convexity)
    """
    return (gamma / capital).rename("gamma_normalized")


# ---------------------------------------------------------------------------
# Stress scenarios
# ---------------------------------------------------------------------------


def stress_scenario_pnl(
    capital: float,
    margin: float,
    w10: float,
    dd2: float,
    dd10: float,
    dc2: float,
    dc10: float,
    dy2: float,
    dy10: float,
) -> dict:
    """
    Instantaneous P&L from a user-defined yield shock using a 2nd-order approximation.

    ΔP_leg ≈ -DD × Δy + 0.5 × DC × Δy²

    All yield inputs (dy2, dy10) are in decimal (e.g., 0.01 = 100bps).
    The function uses the current portfolio snapshot (not lagged values).

    Args:
        capital:  current capital
        margin:   margin level
        w10:      10y notional weight in gross position (from df["w10"])
        dd2/10:   dollar durations per unit face (from df["dd2/10"])
        dc2/10:   dollar convexities per unit face (from df["dc2/10"])
        dy2/10:   yield shock in decimal (positive = yield rises)

    Returns:
        dict with:
            duration_pnl_2, duration_pnl_10,
            convexity_pnl_2, convexity_pnl_10,
            duration_pnl (total), convexity_pnl (total),
            total_pnl, pct_of_capital
    """
    pos2 = capital * (1.0 - w10) / margin    # long 2y
    pos10 = -capital * w10 / margin           # short 10y (negative)

    dur_2 = -pos2 * dd2 * dy2
    dur_10 = -pos10 * dd10 * dy10
    cx_2 = 0.5 * pos2 * dc2 * dy2 ** 2
    cx_10 = 0.5 * pos10 * dc10 * dy10 ** 2

    total = dur_2 + dur_10 + cx_2 + cx_10
    return {
        "duration_pnl_2": dur_2,
        "duration_pnl_10": dur_10,
        "convexity_pnl_2": cx_2,
        "convexity_pnl_10": cx_10,
        "duration_pnl": dur_2 + dur_10,
        "convexity_pnl": cx_2 + cx_10,
        "total_pnl": total,
        "pct_of_capital": total / capital * 100.0,
    }


def krd_vector(df: pd.DataFrame, margin: float) -> pd.DataFrame:
    """
    Net key-rate duration (KRD) exposure of the steepener per dollar of capital.

    net_krd_2  = (1 - w10) / margin × dd2     long 2y dollar duration / capital
    net_krd_10 = -w10 / margin × dd10          short 10y dollar duration / capital

    These are the two non-trivial KRD buckets for a 2s10s steepener.
    By DV01-neutral construction: net_krd_2 + net_krd_10 ≈ 0 (net_dv01 ≈ 0).
    The individual exposures are large and opposite — this is the key-rate risk
    that parallel DV01 neutrality does NOT capture.

    Args:
        df:     yield curve DataFrame with w10, dd2, dd10 columns
        margin: margin level (0.10 = 10%, 0.02 = 2%)

    Returns:
        DataFrame with net_krd_2, net_krd_10, net_dv01 (all per dollar of capital)
    """
    net_krd_2 = (1.0 - df["w10"]) / margin * df["dd2"]
    net_krd_10 = -df["w10"] / margin * df["dd10"]
    return pd.DataFrame(
        {
            "net_krd_2": net_krd_2,
            "net_krd_10": net_krd_10,
            "net_dv01": net_krd_2 + net_krd_10,
        },
        index=df.index,
    )


def stress_table(
    scenarios: list[dict],
    df: pd.DataFrame,
    capital: pd.Series,
    margin: float,
) -> pd.DataFrame:
    """
    Apply all named stress scenarios to the most recent portfolio snapshot.

    Config format (from strategy_config.yaml):
        scenarios:
          - name: bear_steepener
            dy2:  0.0      # pct points (÷100 to decimal)
            dy10: 1.0

    Args:
        scenarios: list of dicts (name, dy2, dy10) — dy values in pct points
        df:        yield curve DataFrame
        capital:   capital series
        margin:    margin level

    Returns:
        DataFrame indexed by scenario name, columns: duration_pnl, convexity_pnl,
        total_pnl, pct_of_capital
    """
    last = df.iloc[-1]
    cap_last = float(capital.iloc[-1])

    rows = []
    for s in scenarios:
        result = stress_scenario_pnl(
            capital=cap_last,
            margin=margin,
            w10=float(last["w10"]),
            dd2=float(last["dd2"]),
            dd10=float(last["dd10"]),
            dc2=float(last["dc2"]),
            dc10=float(last["dc10"]),
            dy2=float(s["dy2"]) / 100.0,  # pct points → decimal
            dy10=float(s["dy10"]) / 100.0,
        )
        result["scenario"] = s["name"]
        rows.append(result)

    cols = [
        "duration_pnl", "convexity_pnl", "total_pnl", "pct_of_capital",
        "duration_pnl_2", "duration_pnl_10", "convexity_pnl_2", "convexity_pnl_10",
    ]
    return pd.DataFrame(rows).set_index("scenario")[cols]
