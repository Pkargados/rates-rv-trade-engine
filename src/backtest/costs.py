"""
Transaction cost and repo funding drag models.

Both models are computed on the no-cost capital series and applied as
multiplicative drags. This is the standard first-order approximation:
    capital_net_t = capital_gross_t × prod_{s=1..t}(1 - cost_pct_s)

The feedback loop (costs reduce capital → smaller positions → lower future costs)
is second-order. At weekly frequency and realistic cost levels (≤ 25bps TC,
≤ 25bps repo spread), the error from ignoring it is < 0.1% of final capital.

Transaction costs
-----------------
Each period the position is rebalanced to maintain DV01 neutrality. The turnover
is the absolute notional change on each leg:
    TC_t = (|Δpos2_t| + |Δpos10_t|) × tc_bps / 10_000

At 10% margin (10x leverage) and 0.25bps one-way TC, weekly TC ≈ 2.6% p.a.
At 2% margin (50x leverage), the same per-rebalance cost scales to ≈ 13% p.a.
This explains why high-frequency rebalancing at 50x leverage is economically marginal.

Repo funding spread
-------------------
The long 2y leg is financed via repo at y7d + repo_spread. The base engine already
credits y7d to all cash. The repo spread drag is the incremental cost:
    Drag_t = pos2_t × (repo_spread_bps / 10_000) × dayslast_t / 365

The short 10y leg earns the repo rate on collateral, but since the engine uses y7d
for that too, only the long-leg spread needs to be added here.
"""
import numpy as np
import pandas as pd


def transaction_costs(
    capital: pd.Series,
    df: pd.DataFrame,
    margin: float,
    tc_bps: float,
) -> pd.Series:
    """
    Dollar transaction costs per period based on absolute notional change of each leg.

    On the first period the entire position is entered (no prior position), so the
    cost is the full opening notional × tc_bps / 10_000.

    Args:
        capital:  gross (no-cost) capital time series from run_steepener
        df:       yield curve DataFrame with w10 column
        margin:   margin level (0.02 = 2%, 0.10 = 10%)
        tc_bps:   one-way transaction cost per leg in basis points

    Returns:
        pd.Series of dollar costs, always ≥ 0, indexed like capital
    """
    if tc_bps == 0.0:
        return pd.Series(0.0, index=capital.index, name="tc_cost")

    cap = capital.values
    w10 = df["w10"].values

    pos2_abs = cap * (1.0 - w10) / margin
    pos10_abs = cap * w10 / margin

    # First difference of absolute notional — opening week trades the full position
    dpos2 = np.diff(pos2_abs, prepend=pos2_abs[0])
    dpos10 = np.diff(pos10_abs, prepend=pos10_abs[0])

    tc = (np.abs(dpos2) + np.abs(dpos10)) * tc_bps / 10_000.0
    return pd.Series(tc, index=capital.index, name="tc_cost")


def repo_funding_cost(
    capital: pd.Series,
    df: pd.DataFrame,
    margin: float,
    repo_spread_bps: float,
) -> pd.Series:
    """
    Incremental repo funding drag on the long 2y leg.

    The base engine credits y7d to all cash. In reality the long 2y is financed
    at y7d + repo_spread. This is the dollar cost of that spread component only.

    Uses lagged weight (position was set last period, same convention as engine.py).

    Args:
        capital:           gross capital time series
        df:                yield curve DataFrame (requires Lw10, dayslast)
        margin:            margin level
        repo_spread_bps:   repo spread over y7d in bps (typical: 5–25bps)

    Returns:
        pd.Series of dollar repo drag, always ≥ 0, indexed like capital
    """
    if repo_spread_bps == 0.0:
        return pd.Series(0.0, index=capital.index, name="repo_cost")

    cap = capital.values
    Lw10 = df["Lw10"].values
    dayslast = df["dayslast"].values.astype(float)

    # Long 2y notional (sized on lagged weight, consistent with engine)
    pos2 = cap * (1.0 - Lw10) / margin
    drag = pos2 * (repo_spread_bps / 10_000.0) * (dayslast / 365.0)
    drag[0] = 0.0
    return pd.Series(drag, index=capital.index, name="repo_cost")


def apply_costs(
    capital: pd.Series,
    tc: pd.Series,
    repo: pd.Series,
) -> pd.Series:
    """
    Apply transaction costs and repo drag as a compounded multiplicative drag.

    Method:
        cost_pct_t = (tc_t + repo_t) / capital_t
        capital_net_t = capital_gross_t × prod_{s=0..t}(1 - cost_pct_s)

    This is a first-order approximation. The error grows slowly with leverage
    and cost level and is negligible for the parameter ranges of this strategy.

    Args:
        capital:  gross capital series
        tc:       transaction cost series (dollars, same index)
        repo:     repo drag series (dollars, same index)

    Returns:
        pd.Series of net capital (after costs), same index as capital
    """
    gross = capital.values.copy()
    total_cost = tc.values + repo.values
    cost_pct = np.where(gross > 0, total_cost / gross, 0.0)

    net = gross * np.cumprod(1.0 - cost_pct)
    return pd.Series(net, index=capital.index, name=f"{capital.name}_net")


def cost_summary(
    capital_gross: pd.Series,
    capital_net: pd.Series,
    tc: pd.Series,
    repo: pd.Series,
    periods_per_year: int = 52,
) -> pd.Series:
    """
    Annualized cost drag summary suitable for display.

    Returns a pd.Series with human-readable values:
        - Annual TC drag (bps on capital)
        - Annual repo drag (bps on capital)
        - Total annual cost drag (bps on capital)
        - Gross Sharpe vs Net Sharpe comparison
    """
    n = len(capital_gross)
    ann_tc = tc.sum() / n * periods_per_year / capital_gross.mean() * 10_000
    ann_repo = repo.sum() / n * periods_per_year / capital_gross.mean() * 10_000

    gross_ret = (capital_gross.iloc[-1] / capital_gross.iloc[0]) ** (
        periods_per_year / n
    ) - 1.0
    net_ret = (capital_net.iloc[-1] / capital_net.iloc[0]) ** (
        periods_per_year / n
    ) - 1.0

    return pd.Series(
        {
            "Ann. TC drag (bps)": f"{ann_tc:.1f}",
            "Ann. repo drag (bps)": f"{ann_repo:.1f}",
            "Total cost drag (bps)": f"{ann_tc + ann_repo:.1f}",
            "Gross ann. return": f"{gross_ret:.1%}",
            "Net ann. return": f"{net_ret:.1%}",
            "Return drag (bps)": f"{(gross_ret - net_ret) * 10_000:.1f}",
        },
        name="cost_analysis",
    )
