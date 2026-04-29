"""
2s10s DV01-Neutral Steepener Strategy
======================================

Trade construction:
    - Short 10y Treasury (zero-coupon approximation)
    - Long hr = DV01(10y) / DV01(2y) units of 2y Treasury
    - Net DV01 ≈ 0: parallel yield curve shifts produce near-zero P&L

Economic rationale:
    The steepener profits when the 10s-2s yield spread widens (curve steepens).
    This happens when long rates rise faster than short rates — typically early
    in a hiking cycle or during periods of fiscal expansion.

Risk profile:
    - DV01 ≈ 0 (parallel shift neutral by construction)
    - Net short convexity: 10y convexity >> hr × 2y convexity, so large yield
      moves in either direction hurt the steepener
    - Positive carry in a normal curve: the DV01-neutral sizing creates a much
      larger long 2y position than short 10y, so net yield earned is positive
    - Positive rolldown when the curve is upward sloping: the 2y slides to
      lower yields faster than the 10y

Usage:
    from pathlib import Path
    from src.strategies import Steepener2s10s

    strat = Steepener2s10s(
        data_path=Path("data/feds200628.csv"),
        margin=0.10,
        initial=1_000_000,
    ).build().run()

    print(strat.capital.tail())
    print(strat.attribution.tail())
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..curves.construction import (
    load_nss_parameters,
    resample_weekly,
    add_maturities,
    build_yield_curve,
)
from ..instruments.zero_coupon import add_prices_and_risk
from ..risk.metrics import net_dollar_gamma, dv01_series
from ..risk.var import annualized_convexity_drag, gamma_normalized as _gamma_normalized, krd_vector
from ..backtest.engine import (
    compute_portfolio_weights,
    run_steepener,
    run_steepener_with_costs,
    run_steepener_with_deleveraging,
)
from ..backtest.attribution import compute_attribution


class Steepener2s10s:
    """
    2s10s DV01-neutral steepener strategy object.

    Exposes per-period time series:
        capital       — cumulative capital in dollars
        pnl           — dollar P&L per period
        cumulative_return — % return relative to initial capital
        dv01          — net DV01 ($/1bp); should be near zero
        gamma         — net dollar convexity (negative = short convexity)
        carry         — pure carry component (yield × Δt per leg)
        rolldown      — rolldown component (price change from curve passage)
        attribution   — full P&L decomposition DataFrame
        spread        — 2s10s yield spread in basis points
        capital_net   — capital after transaction costs and repo drag
        gamma_normalized — net dollar gamma as fraction of capital
        convexity_drag   — annualized convexity cost in dollars

    Parameters:
        data_path:        path to feds200628.csv
        margin:           margin requirement (0.10 = 10%, 0.02 = 2%)
        initial:          starting capital in dollars
        start:            backtest start date
        end:              backtest end date
        tc_bps:           one-way transaction cost per leg in basis points (default 0)
        repo_spread_bps:  repo spread over y7d on the long 2y leg (default 0)
    """

    def __init__(
        self,
        data_path: Path,
        margin: float = 0.10,
        initial: float = 1_000_000,
        start: str = "1983-12-30",
        end: str = "2024-09-30",
        tc_bps: float = 0.0,
        repo_spread_bps: float = 0.0,
    ) -> None:
        self.data_path = data_path
        self.margin = margin
        self.initial = initial
        self.start = start
        self.end = end
        self.tc_bps = tc_bps
        self.repo_spread_bps = repo_spread_bps

        self._df: pd.DataFrame | None = None
        self._capital: pd.Series | None = None
        self._capital_net: pd.Series | None = None
        self._attribution: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Build pipeline
    # ------------------------------------------------------------------

    def build(self) -> "Steepener2s10s":
        """
        Load data and construct all yield curve, pricing, and risk columns.
        Must be called before run().
        """
        raw = load_nss_parameters(self.data_path, self.start, self.end)
        weekly = resample_weekly(raw)
        with_mat = add_maturities(weekly)
        with_yld = build_yield_curve(with_mat)
        with_pri = add_prices_and_risk(with_yld)
        self._df = compute_portfolio_weights(with_pri)
        krd = krd_vector(self._df, self.margin)
        self._df["net_krd_2"] = krd["net_krd_2"]
        self._df["net_krd_10"] = krd["net_krd_10"]
        self._df["net_dv01"] = krd["net_dv01"]
        return self

    # ------------------------------------------------------------------
    # Run backtest
    # ------------------------------------------------------------------

    def run(self) -> "Steepener2s10s":
        """
        Compute capital evolution and full return attribution.
        If tc_bps or repo_spread_bps are non-zero, also computes net capital.
        Requires build() to have been called first.
        """
        if self._df is None:
            raise RuntimeError("Call build() before run().")
        self._capital, self._capital_net = run_steepener_with_costs(
            self._df, self.margin, self.initial, self.tc_bps, self.repo_spread_bps
        )
        self._attribution = compute_attribution(self._df, self._capital, self.margin)
        return self

    # ------------------------------------------------------------------
    # Output properties
    # ------------------------------------------------------------------

    @property
    def capital(self) -> pd.Series:
        """Cumulative capital in dollars."""
        return self._capital

    @property
    def pnl(self) -> pd.Series:
        """Dollar P&L per period (first-difference of capital)."""
        cap = self._capital.values
        pnl = np.empty_like(cap)
        pnl[0] = 0.0
        pnl[1:] = np.diff(cap)
        return pd.Series(pnl, index=self._capital.index, name="pnl")

    @property
    def cumulative_return(self) -> pd.Series:
        """Cumulative return as % relative to initial capital."""
        return (self._capital / self.initial - 1.0) * 100.0

    @property
    def dv01(self) -> pd.Series:
        """
        Net DV01 in dollars per 1bp.

        For a correctly hedged steepener this should be near zero.
        Residual DV01 arises from weekly rebalancing lag and rounding in the NSS model.
        """
        df = self._df
        cap = self._capital.values
        pos2 = cap * (1.0 - df["w10"].values) / self.margin
        pos10 = -cap * df["w10"].values / self.margin
        dv01 = dv01_series(pos2, pos10, df["dd2"].values, df["dd10"].values)
        return pd.Series(dv01, index=df.index, name="dv01")

    @property
    def gamma(self) -> pd.Series:
        """
        Net dollar convexity through time.

        Formula: 0.5 * (hr * dc2 - dc10) * notional

        Interpretation:
            gamma < 0 → short convexity (typical for the steepener)
            A 10bp parallel shock generates P&L ≈ gamma × (0.001)²

        The steepener is structurally short convexity. This drag is larger at
        high leverage (small margin) and in volatile rate environments.
        """
        df = self._df
        notional = self._capital.values / self.margin
        g = net_dollar_gamma(
            df["hr"].values,
            df["dc2"].values,
            df["dc10"].values,
            notional=notional,
        )
        return pd.Series(g, index=df.index, name="dollar_gamma")

    @property
    def carry(self) -> pd.Series:
        """Dollar carry per period (yield × Δt for each bond leg + cash interest)."""
        return self._attribution["pure_carry_ret"].rename("carry")

    @property
    def rolldown(self) -> pd.Series:
        """
        Dollar rolldown per period.
        Price gain from holding the bond as it ages, using the prior week's yield curve.
        """
        return self._attribution["rolldown_ret"].rename("rolldown")

    @property
    def attribution(self) -> pd.DataFrame:
        """Full return attribution DataFrame."""
        return self._attribution

    @property
    def spread(self) -> pd.Series:
        """2s10s yield spread in basis points (10y − 2y)."""
        return (self._df["y10"] - self._df["y2"]) * 10_000.0

    @property
    def capital_net(self) -> pd.Series:
        """
        Capital after transaction costs and repo drag.

        Equals capital_gross when tc_bps = repo_spread_bps = 0 (default).
        The difference illustrates the leverage amplification of frictional costs:
        at 2% margin a 0.25bps per-leg TC becomes ≈ 13% p.a. drag on capital.
        """
        return self._capital_net

    @property
    def gamma_normalized(self) -> pd.Series:
        """
        Net dollar gamma as a fraction of current capital.

        gamma_normalized = dollar_gamma / capital

        Dimensionless. For the steepener, typically in [-2, -0.5] at 10% margin
        and 5× more negative at 2% margin.

        Interpretation: a value of -1.0 means a 10bp parallel shock generates
        P&L ≈ -1.0 × (0.001)² × capital = -$1 per $1M of capital (immaterial),
        but at 2% margin the same shock generates -5 × (0.001)² × capital.
        """
        return _gamma_normalized(self.gamma, self._capital)

    def convexity_drag(self, vol_window: int = 52) -> pd.Series:
        """
        Annualized convexity drag through time: gamma_t × realized_annual_variance_t.

        For the steepener (negative gamma), this is always ≤ 0.

        Computed as:
            drag_t = gamma_t × σ²_annual_t
            σ²_annual = rolling(vol_window).var(parallel_dy) × 52

        where parallel_dy = (dy2 + dy10) / 2 proxies a parallel rate shift.

        This quantifies the annualized dollar cost of being short convexity given
        the realized rate volatility. In high-vol regimes (2022), this drag can
        exceed the carry earned over several years.

        Args:
            vol_window: rolling window for realized variance (default 52 = 1 year)
        """
        return annualized_convexity_drag(self.gamma, self._df, vol_window)

    def run_deleveraged(
        self,
        dd_threshold: float = -0.20,
        scale_dd: float = 0.50,
        scale_funding: float = 0.70,
    ) -> dict:
        """
        Run the steepener with dynamic deleveraging rules.

        Two triggers (both use lagged state — no look-ahead):
            A. Drawdown trigger: if drawdown < dd_threshold, scale leverage by scale_dd
            B. Funding trigger:  if funding z-score > 1.5σ, scale leverage by scale_funding
            Combined:            scaling = min(active triggers); 1.0 if none active

        DV01 neutrality is preserved: scaling applies uniformly to both legs,
        so net DV01 = (original net DV01) × scaling ≈ 0.

        Args:
            dd_threshold:  drawdown level that fires the drawdown trigger (default -0.20)
            scale_dd:      leverage multiplier when drawdown fires (default 0.50)
            scale_funding: leverage multiplier when funding stress fires (default 0.70)

        Returns:
            dict with keys:
                'capital'            — pd.Series, cumulative capital
                'scaling'            — pd.Series, scale factor applied each week
                'effective_leverage' — pd.Series, gross leverage = scaling / margin
        """
        from ..utils.regimes import funding_stress_regime

        stressed = (
            funding_stress_regime(self._df["y7d"]).values == "stressed"
        )
        capital, scaling, eff_lev = run_steepener_with_deleveraging(
            self._df,
            self.margin,
            self.initial,
            dd_threshold=dd_threshold,
            scale_dd=scale_dd,
            scale_funding=scale_funding,
            funding_stressed=stressed,
        )
        return {
            "capital": capital,
            "scaling": scaling,
            "effective_leverage": eff_lev,
        }

    @property
    def krd(self) -> pd.DataFrame:
        """
        Net KRD exposure per dollar of capital: net_krd_2, net_krd_10, net_dv01.

        Shows that DV01 ≈ 0 (net_dv01) while individual key-rate exposures
        are large and opposite. A non-parallel shock (e.g. 2y up 75bps, 10y flat)
        generates full P&L = net_krd_2 × Δy2 — not offset by the 10y hedge.
        """
        return self._df[["net_krd_2", "net_krd_10", "net_dv01"]]

    @property
    def data(self) -> pd.DataFrame:
        """Full yield curve and analytics DataFrame."""
        return self._df

    # ------------------------------------------------------------------
    # Convenience: run both margin levels
    # ------------------------------------------------------------------

    @classmethod
    def run_both_margins(
        cls,
        data_path: Path,
        initial: float = 1_000_000,
        start: str = "1983-12-30",
        end: str = "2024-09-30",
        tc_bps: float = 0.0,
        repo_spread_bps: float = 0.0,
    ) -> dict:
        """
        Run steepener at 2% and 10% margin simultaneously.
        Returns a dict with keys '2pct' and '10pct', each a Steepener2s10s instance.

        The yield curve is built only once and reused for both margins.
        Optional cost parameters apply to both margin levels.
        """
        base = cls(
            data_path, margin=0.10, initial=initial, start=start, end=end,
            tc_bps=tc_bps, repo_spread_bps=repo_spread_bps,
        )
        base.build()
        base.run()

        low = cls(
            data_path, margin=0.02, initial=initial, start=start, end=end,
            tc_bps=tc_bps, repo_spread_bps=repo_spread_bps,
        )
        low._df = base._df          # reuse already-built DataFrame
        low._capital, low._capital_net = run_steepener_with_costs(
            low._df, low.margin, low.initial, low.tc_bps, low.repo_spread_bps
        )
        low._attribution = compute_attribution(low._df, low._capital, low.margin)

        return {"10pct": base, "2pct": low}
