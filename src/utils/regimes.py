"""
Rule-based regime classification for yield curve analysis.

Two independent classification dimensions are computed on the weekly DataFrame:

    1. Fed cycle (fed_regime): hiking / cutting / hold
       Looks at the rolling 13-week change in y7d (the 1-week NSS zero rate),
       which is the best available proxy for the Fed Funds rate in the NSS data.

    2. Curve shape (curve_shape): steepening / flattening / inverted
       Looks at the level and 13-week direction of the 2s10s spread.

Design rationale
----------------
Simple threshold rules are preferred over clustering or ML for two reasons:

(a) Interpretability — any trader can replicate the classification by hand:
    "Did the short rate rise more than 25bps over the last quarter? If yes, hiking."

(b) Stability — thresholds do not change in-sample. A regime label assigned in
    1994 is not affected by data added in 2020. This is essential for an honest
    regime-conditional performance analysis.

Parameter defaults
------------------
    window = 13 weeks ≈ 1 quarter: matches standard Fed meeting cadence
    hike_threshold = +25bps over 13 weeks: meaningful but not noise-sensitive
    cut_threshold = -25bps over 13 weeks
    direction_threshold = +/-10bps for curve shape direction

These can be overridden via function arguments for sensitivity analysis.
"""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Fed cycle
# ---------------------------------------------------------------------------


def fed_cycle_regime(
    y7d: pd.Series,
    window: int = 13,
    hike_threshold_bps: float = 25.0,
    cut_threshold_bps: float = 25.0,
) -> pd.Series:
    """
    Classify each weekly observation as: 'hiking', 'cutting', or 'hold'.

    Method:
        Δy7d = y7d_t - y7d_{t-window}  (rolling N-week rate change)

        'hiking'  if Δy7d > +hike_threshold_bps
        'cutting' if Δy7d < -cut_threshold_bps
        'hold'    otherwise

    The first `window` observations are NaN (insufficient history).

    Args:
        y7d:                1-week zero rate (annual compounding decimal)
        window:             lookback in weeks (default 13 ≈ 1 quarter)
        hike_threshold_bps: minimum bps rise to classify as hiking
        cut_threshold_bps:  minimum bps fall to classify as cutting (positive value)

    Returns:
        pd.Series[str] labeled 'hiking', 'cutting', 'hold', or pd.NA
    """
    dy7d_bp = (y7d - y7d.shift(window)) * 10_000.0

    regime = pd.array(["hold"] * len(y7d), dtype=pd.StringDtype())
    regime[dy7d_bp > hike_threshold_bps] = "hiking"
    regime[dy7d_bp < -cut_threshold_bps] = "cutting"
    regime[dy7d_bp.isna()] = pd.NA

    return pd.Series(regime, index=y7d.index, name="fed_regime")


# ---------------------------------------------------------------------------
# Curve shape
# ---------------------------------------------------------------------------


def curve_shape_regime(
    spread_bps: pd.Series,
    window: int = 13,
    direction_threshold_bps: float = 10.0,
) -> pd.Series:
    """
    Classify the yield curve shape as: 'steepening', 'flattening', 'inverted', or 'hold'.

    Method:
        Level check first: if 2s10s spread < 0 → 'inverted' regardless of direction.
        Then direction: N-week change in spread:
            'steepening' if Δspread > +direction_threshold (curve becoming more normal)
            'flattening' if Δspread < -direction_threshold (curve losing slope)
            'hold'       if |Δspread| ≤ direction_threshold (steady)

    Args:
        spread_bps:             2s10s yield spread in basis points (10y − 2y)
        window:                 lookback in weeks for direction check
        direction_threshold_bps: minimum bps change to classify direction

    Returns:
        pd.Series[str] labeled 'steepening', 'flattening', 'inverted', 'hold', or pd.NA
    """
    d_spread = spread_bps - spread_bps.shift(window)

    shape = pd.array(["hold"] * len(spread_bps), dtype=pd.StringDtype())

    mask_inverted = spread_bps < 0
    mask_normal = ~mask_inverted
    shape[mask_inverted] = "inverted"
    shape[mask_normal & (d_spread > direction_threshold_bps)] = "steepening"
    shape[mask_normal & (d_spread < -direction_threshold_bps)] = "flattening"
    shape[d_spread.isna()] = pd.NA

    return pd.Series(shape, index=spread_bps.index, name="curve_shape")


# ---------------------------------------------------------------------------
# Funding regime
# ---------------------------------------------------------------------------


def funding_stress_regime(
    y7d: pd.Series,
    window: int = 52,
    z_threshold: float = 1.5,
) -> pd.Series:
    """
    Classify each week as 'stressed' or 'normal' based on how elevated
    the short rate is relative to its recent history.

    Proxy:
        funding_z_t = (y7d_t - rolling_mean(y7d, window)) / rolling_std(y7d, window)
        'stressed' if funding_z > z_threshold
        'normal'   otherwise

    Rationale:
        When the short rate is significantly above its trailing average, the cost
        of repo-financing the long leg (and rolling short-term collateral) is
        elevated relative to what was priced into the trade entry. This proxies
        the funding tightness that repo desks and prime brokers impose in practice.

        Historical hits (approximate, using 52w window, z > 1.5):
            1994    — Fed surprised the market with aggressive hikes
            2006-07 — Fed held rates at 5.25% while the curve inverted
            2018-19 — late-cycle hiking; repo stressed Sep 2019
            2022-23 — fastest hiking cycle in 40 years

    No external data required. Uses the NSS-derived y7d series only.

    Args:
        y7d:         1-week zero rate (annual compounding decimal)
        window:      rolling lookback in weeks (default 52 = 1 year)
        z_threshold: z-score threshold to classify as 'stressed' (default 1.5)

    Returns:
        pd.Series[str] — 'stressed', 'normal', or pd.NA (first `window` obs)
    """
    roll_mean = y7d.rolling(window).mean()
    roll_std = y7d.rolling(window).std()
    funding_z = (y7d - roll_mean) / roll_std.replace(0, np.nan)

    regime = pd.array(["normal"] * len(y7d), dtype=pd.StringDtype())
    regime[funding_z > z_threshold] = "stressed"
    regime[funding_z.isna()] = pd.NA

    return pd.Series(regime, index=y7d.index, name="funding_regime")


# ---------------------------------------------------------------------------
# DataFrame enrichment
# ---------------------------------------------------------------------------


def add_regimes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add fed_regime, curve_shape, and funding_regime columns to the yield curve DataFrame.

    Requires y7d, y2, y10 columns (standard output of build_yield_curve).

    Returns a copy with three new string columns:
        'fed_regime'     — hiking / cutting / hold
        'curve_shape'    — steepening / flattening / inverted / hold
        'funding_regime' — stressed / normal
    """
    df = df.copy()
    spread_bps = (df["y10"] - df["y2"]) * 10_000.0
    df["fed_regime"] = fed_cycle_regime(df["y7d"])
    df["curve_shape"] = curve_shape_regime(spread_bps)
    df["funding_regime"] = funding_stress_regime(df["y7d"])
    return df


# ---------------------------------------------------------------------------
# Regime-conditional performance
# ---------------------------------------------------------------------------


def regime_performance(
    capital: pd.Series,
    regimes: pd.Series,
    periods_per_year: int = 52,
) -> pd.DataFrame:
    """
    Annualized strategy performance split by regime label.

    Args:
        capital:         weekly capital series
        regimes:         pd.Series of regime labels (same index as capital)
        periods_per_year: 52 for weekly data

    Returns:
        DataFrame indexed by regime, columns:
            ann_return, ann_vol, sharpe, n_weeks, pct_of_sample
    """
    returns = capital.pct_change().dropna()
    aligned = regimes.reindex(returns.index)
    total_weeks = len(returns)

    rows = []
    for regime in sorted(aligned.dropna().unique()):
        mask = aligned == regime
        r = returns[mask]
        n = len(r)
        if n < 4:
            continue

        ann_ret = (1.0 + r.mean()) ** periods_per_year - 1.0
        ann_vol = r.std() * np.sqrt(periods_per_year)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else float("nan")
        pct_sample = n / total_weeks * 100.0

        rows.append(
            {
                "regime": regime,
                "ann_return": ann_ret,
                "ann_vol": ann_vol,
                "sharpe": sharpe,
                "n_weeks": n,
                "pct_of_sample": pct_sample,
            }
        )

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .set_index("regime")
        .sort_values("ann_return", ascending=False)
    )


def regime_performance_table(
    capital_dict: dict,
    regimes: pd.Series,
    periods_per_year: int = 52,
) -> pd.DataFrame:
    """
    Cross-table of regime performance for multiple capital series (e.g., 2% vs 10% margin).

    Args:
        capital_dict: {"10% margin": series_10, "2% margin": series_2, ...}
        regimes:      regime labels series

    Returns:
        DataFrame with MultiIndex (regime, metric) rows and strategy names as columns
    """
    frames = {
        label: regime_performance(cap, regimes, periods_per_year)
        for label, cap in capital_dict.items()
    }
    return pd.concat(frames, axis=1)
