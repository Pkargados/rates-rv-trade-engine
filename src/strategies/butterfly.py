"""
2s5s10s DV01-Neutral Butterfly Strategy
=========================================

Trade construction
------------------
Position: long 5y center, short 2y and 10y wings.

Equal-wing-DV01 constraint ensures each wing contributes exactly half the
total dollar duration of the center, giving a net DV01 of zero:

    hr2  = DD5 / (2 × DD2)    units of 2y shorted per unit of 5y long
    hr10 = DD5 / (2 × DD10)   units of 10y shorted per unit of 5y long

    DV01 check:
        Long 5y:     +DD5
        Short 2y:    −hr2  × DD2 = −DD5/2
        Short 10y:   −hr10 × DD10 = −DD5/2
        Net:          DD5 − DD5/2 − DD5/2 = 0  ✓

Butterfly spread (economic signal)
------------------------------------
    BF_spread = 2 × y5 − y2 − y10   (basis points)

Positive BF_spread means the 5y yield is above the midpoint of the 2y and 10y
yields — the curve is "concave" at 5y. The long-center butterfly LOSES when
BF_spread widens (5y cheapens relative to wings), and PROFITS when it narrows
(5y richens). This is unintuitive vs. the steepener: here the long position
is in the asset you want to see APPRECIATE (yield fall).

Economic rationale
------------------
The butterfly captures changes in curve curvature at the 5y point, which is
most sensitive to:
  - Fed forward guidance (affects the front-intermediate part of the curve)
  - Term premium changes (affects the long end)
  - Flight-to-safety episodes (flatten wings unevenly)
  - Regime transitions between hiking and cutting cycles

Risk profile
------------
  - DV01 ≈ 0 (by construction)
  - Net convexity: the sign depends on the ratio of wing convexities to center
    convexity. With equal-DV01 wings:
        net_gamma ∝ 0.5 × (hr2 × dc2 + hr10 × dc10 − dc5)
    The 10y wing (long convexity from shorting a high-convexity bond) gives
    negative convexity when shorted. The net gamma can switch sign over time.
  - Carry: ambiguous, depends on curve shape at the 5y point

Interface
---------
Identical to Steepener2s10s: build().run() → capital, pnl, attribution, gamma,
carry, rolldown, spread, dv01.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..curves.construction import (
    load_nss_parameters,
    resample_weekly,
    add_maturities,
    add_5y_maturity,
    build_yield_curve,
    add_5y_yields,
)
from ..instruments.zero_coupon import add_prices_and_risk, add_5y_prices_and_risk
from ..backtest.attribution import compute_attribution


class Butterfly2s5s10s:
    """
    2s5s10s DV01-neutral butterfly strategy.

    Equal-wing-DV01 construction:
        Short 2y and 10y wings, each contributing exactly DD5/2 of dollar duration.
        Long 5y center. Net DV01 = 0 by construction.

    Exposes the same interface as Steepener2s10s:
        capital, pnl, cumulative_return, dv01, gamma, carry, rolldown,
        attribution, spread, data

    Parameters:
        data_path:  path to feds200628.csv
        margin:     margin requirement (0.10 = 10%, 0.02 = 2%)
        initial:    starting capital in dollars
        start:      backtest start date
        end:        backtest end date
    """

    def __init__(
        self,
        data_path: Path,
        margin: float = 0.10,
        initial: float = 1_000_000,
        start: str = "1983-12-30",
        end: str = "2024-09-30",
    ) -> None:
        self.data_path = data_path
        self.margin = margin
        self.initial = initial
        self.start = start
        self.end = end

        self._df: pd.DataFrame | None = None
        self._capital: pd.Series | None = None
        self._attribution: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Build pipeline
    # ------------------------------------------------------------------

    def build(self) -> "Butterfly2s5s10s":
        """
        Load data and construct all yield curve, pricing, and risk columns.
        Extends the 2s10s pipeline with 5y analytics.
        """
        raw = load_nss_parameters(self.data_path, self.start, self.end)
        weekly = resample_weekly(raw)
        with_mat = add_maturities(weekly)
        with_mat5 = add_5y_maturity(with_mat)
        with_yld = build_yield_curve(with_mat5)
        with_yld5 = add_5y_yields(with_yld)
        with_pri = add_prices_and_risk(with_yld5)
        with_pri5 = add_5y_prices_and_risk(with_pri)
        self._df = self._compute_butterfly_weights(with_pri5)
        return self

    # ------------------------------------------------------------------
    # Butterfly weight computation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_butterfly_weights(df: pd.DataFrame) -> pd.DataFrame:
        """
        Add equal-wing-DV01 hedge ratios and normalized notional weights.

        Columns added:
            hr2   — units of 2y shorted per unit of 5y long
            hr10  — units of 10y shorted per unit of 5y long
            BF_gross — combined notional per unit of 5y face
            wB5   — 5y fraction of gross (long)
            wB2   — 2y fraction of gross (short)
            wB10  — 10y fraction of gross (short)
            LwB5, LwB2, LwB10 — lagged weights
        """
        df = df.copy()

        # Equal-wing-DV01 hedge ratios
        df["hr2"] = df["dd5"] / (2.0 * df["dd2"])     # short this many 2y per 5y
        df["hr10"] = df["dd5"] / (2.0 * df["dd10"])   # short this many 10y per 5y

        # Gross notional per unit of 5y face
        df["BF_gross"] = df["p5"] + df["hr2"] * df["p2"] + df["hr10"] * df["p10"]

        # Notional weights (all positive; long 5y, short 2y and 10y)
        df["wB5"] = df["p5"] / df["BF_gross"]
        df["wB2"] = df["hr2"] * df["p2"] / df["BF_gross"]
        df["wB10"] = df["hr10"] * df["p10"] / df["BF_gross"]

        # Lagged weights (sizing uses prior period values, same convention as steepener)
        df["LwB5"] = df["wB5"].shift(1)
        df["LwB2"] = df["wB2"].shift(1)
        df["LwB10"] = df["wB10"].shift(1)

        return df

    # ------------------------------------------------------------------
    # P&L engine (vectorized)
    # ------------------------------------------------------------------

    def _run_engine(self) -> pd.Series:
        """
        Compute cumulative capital for the butterfly, fully vectorized.

        Position weights (all based on lagged values):
            w_5:  = +LwB5 / margin        (long center)
            w_2:  = -LwB2 / margin        (short 2y wing)
            w_10: = -LwB10 / margin       (short 10y wing)
            w_cash = 1 + (LwB2 + LwB10 - LwB5) / margin
                   = 1 + (1 - 2×LwB5) / margin

        All weights sum to 1 by construction (verified algebraically):
            w_cash + w_5 - w_2 - w_10
            = (1 + (1-2LwB5)/m) + LwB5/m - LwB2/m - LwB10/m
            = 1 + (1 - 2LwB5 + LwB5 - LwB2 - LwB10) / m
            = 1 + (1 - LwB5 - LwB2 - LwB10) / m
            = 1 + 0 = 1  ✓  (because wB5+wB2+wB10 = 1)

        Bond returns use current NSS params at rolled-down maturities (p_rd / Lp),
        consistent with the steepener engine.
        """
        df = self._df
        margin = self.margin

        LwB5 = df["LwB5"].values
        LwB2 = df["LwB2"].values
        LwB10 = df["LwB10"].values
        Ly7d = df["Ly7d"].values
        dayslast = df["dayslast"].values.astype(float)

        Lp5 = df["Lp5"].values
        Lp2 = df["Lp2"].values
        Lp10 = df["Lp10"].values
        p5rd = df["p5rd"].values
        p2rd = df["p2rd"].values
        p10rd = df["p10rd"].values

        # Cash weight
        w_cash = 1.0 + (LwB2 + LwB10 - LwB5) / margin

        # Bond returns
        r_cash = (1.0 + Ly7d) ** (dayslast / 365.0) - 1.0
        r_5 = np.where(Lp5 > 0, p5rd / Lp5 - 1.0, 0.0)
        r_2 = np.where(Lp2 > 0, p2rd / Lp2 - 1.0, 0.0)
        r_10 = np.where(Lp10 > 0, p10rd / Lp10 - 1.0, 0.0)

        # Portfolio gross return
        gross_return = (
            1.0
            + w_cash * r_cash
            + (LwB5 / margin) * r_5
            - (LwB2 / margin) * r_2
            - (LwB10 / margin) * r_10
        )
        gross_return[0] = 1.0

        return pd.Series(
            self.initial * np.cumprod(gross_return),
            index=df.index,
            name=f"butterfly_m{int(margin * 100):02d}pct",
        )

    # ------------------------------------------------------------------
    # Attribution (reuse spread/convexity decomposition)
    # ------------------------------------------------------------------

    def _run_attribution(self) -> pd.DataFrame:
        """
        Decompose butterfly P&L into spread, convexity, rolldown, cash, and residual.

        Adapts compute_attribution() to the three-leg butterfly structure.
        The butterfly positions in dollar terms are:
            pos5  = +Lcap × LwB5 / margin   (long center)
            pos2  = -Lcap × LwB2 / margin   (short 2y wing)
            pos10 = -Lcap × LwB10 / margin  (short 10y wing)
        """
        df = self._df
        cap = self._capital.values
        margin = self.margin

        Lcap = np.empty_like(cap)
        Lcap[0] = cap[0]
        Lcap[1:] = cap[:-1]

        LwB5 = df["LwB5"].values
        LwB2 = df["LwB2"].values
        LwB10 = df["LwB10"].values

        pos5 = Lcap * LwB5 / margin     # long 5y
        pos2 = -Lcap * LwB2 / margin    # short 2y
        pos10 = -Lcap * LwB10 / margin  # short 10y
        Lcash = Lcap * (1.0 + (LwB2 + LwB10 - LwB5) / margin)

        # Zero out period 0
        for arr in [pos5, pos2, pos10, Lcash]:
            arr[0] = 0.0

        # --- Prices for exact yield-change decomposition ---
        Lp5   = df["Lp5"].values;   Lp2   = df["Lp2"].values;   Lp10   = df["Lp10"].values
        p5rd  = df["p5rd"].values;  p2rd  = df["p2rd"].values;  p10rd  = df["p10rd"].values
        p5rd_L = df["p5rd_L"].values; p2rd_L = df["p2rd_L"].values; p10rd_L = df["p10rd_L"].values

        # Exact yield-change return (reconciles: yield_change + rolldown + cash = total)
        yc_5  = pos5  * np.where(Lp5  > 0, (p5rd  - p5rd_L)  / Lp5,  0.0)
        yc_2  = pos2  * np.where(Lp2  > 0, (p2rd  - p2rd_L)  / Lp2,  0.0)
        yc_10 = pos10 * np.where(Lp10 > 0, (p10rd - p10rd_L) / Lp10, 0.0)
        yield_change_ret = yc_5 + yc_2 + yc_10

        # Rolldown return (lagged NSS params, consistent denominator)
        roll_5  = pos5  * np.where(Lp5  > 0, p5rd_L  / Lp5  - 1.0, 0.0)
        roll_2  = pos2  * np.where(Lp2  > 0, p2rd_L  / Lp2  - 1.0, 0.0)
        roll_10 = pos10 * np.where(Lp10 > 0, p10rd_L / Lp10 - 1.0, 0.0)
        rolldown_ret = roll_5 + roll_2 + roll_10

        # Cash return
        Ly7d = df["Ly7d"].fillna(0.0).values
        dayslast = df["dayslast"].values.astype(float)
        cash_ret = Lcash * ((1.0 + Ly7d) ** (dayslast / 365.0) - 1.0)

        # Taylor approximation columns (informational)
        Ldd5 = df["Ldd5"].values; Ldd2 = df["Ldd2"].values; Ldd10 = df["Ldd10"].values
        Ldc5 = df["Ldc5"].values; Ldc2 = df["Ldc2"].values; Ldc10 = df["Ldc10"].values
        dy5 = df["dy5"].fillna(0.0).values
        dy2 = df["dy2"].fillna(0.0).values
        dy10 = df["dy10"].fillna(0.0).values

        spread_ret = (
            -pos5 * Ldd5 * dy5
            - pos2 * Ldd2 * dy2
            - pos10 * Ldd10 * dy10
        )
        convexity_ret = (
            0.5 * pos5 * Ldc5 * dy5**2
            + 0.5 * pos2 * Ldc2 * dy2**2
            + 0.5 * pos10 * Ldc10 * dy10**2
        )
        taylor_error = yield_change_ret - spread_ret - convexity_ret

        # Pure carry (informational)
        Ly5 = df["Ly5"].fillna(0.0).values
        Ly2 = df["Ly2"].fillna(0.0).values
        Ly10 = df["Ly10"].fillna(0.0).values
        dt = dayslast / 365.0
        pure_carry_ret = (
            pos5 * Ly5 * dt
            + pos2 * Ly2 * dt
            + pos10 * Ly10 * dt
            + cash_ret
        )

        # Total return and residual (≈ 0 by construction)
        total_ret = np.diff(cap, prepend=cap[0])
        total_ret[0] = 0.0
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

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self) -> "Butterfly2s5s10s":
        """Run capital evolution and attribution. Requires build() first."""
        if self._df is None:
            raise RuntimeError("Call build() before run().")
        self._capital = self._run_engine()
        self._attribution = self._run_attribution()
        return self

    # ------------------------------------------------------------------
    # Output properties
    # ------------------------------------------------------------------

    @property
    def capital(self) -> pd.Series:
        return self._capital

    @property
    def pnl(self) -> pd.Series:
        cap = self._capital.values
        pnl = np.empty_like(cap)
        pnl[0] = 0.0
        pnl[1:] = np.diff(cap)
        return pd.Series(pnl, index=self._capital.index, name="pnl")

    @property
    def cumulative_return(self) -> pd.Series:
        return (self._capital / self.initial - 1.0) * 100.0

    @property
    def dv01(self) -> pd.Series:
        """Net DV01 of the butterfly. Should be near zero by construction."""
        df = self._df
        cap = self._capital.values
        pos5 = cap * df["wB5"].values / self.margin
        pos2 = -cap * df["wB2"].values / self.margin
        pos10 = -cap * df["wB10"].values / self.margin
        net = (
            pos5 * df["dd5"].values
            + pos2 * df["dd2"].values
            + pos10 * df["dd10"].values
        ) / 10_000.0
        return pd.Series(net, index=df.index, name="dv01")

    @property
    def gamma(self) -> pd.Series:
        """
        Net dollar convexity through time.

        For the butterfly:
            net_gamma = 0.5 × (pos5×dc5 + pos2×dc2 + pos10×dc10) × 1

        pos5 > 0, pos2 < 0, pos10 < 0. The sign of net gamma depends on the
        relative convexities. Unlike the steepener, the butterfly's net gamma
        is not structurally negative — it depends on the curve shape.
        """
        df = self._df
        cap = self._capital.values
        margin = self.margin
        pos5 = cap * df["wB5"].values / margin
        pos2 = -cap * df["wB2"].values / margin
        pos10 = -cap * df["wB10"].values / margin
        g = 0.5 * (
            pos5 * df["dc5"].values
            + pos2 * df["dc2"].values
            + pos10 * df["dc10"].values
        )
        return pd.Series(g, index=df.index, name="dollar_gamma")

    @property
    def carry(self) -> pd.Series:
        return self._attribution["pure_carry_ret"].rename("carry")

    @property
    def rolldown(self) -> pd.Series:
        return self._attribution["rolldown_ret"].rename("rolldown")

    @property
    def attribution(self) -> pd.DataFrame:
        return self._attribution

    @property
    def spread(self) -> pd.Series:
        """
        Butterfly spread in basis points: 2×y5 − y2 − y10.

        Positive = 5y yield is above the 2y/10y midpoint (curve is concave at 5y).
        This is the primary signal for the long-center butterfly.
        """
        df = self._df
        bf_spread_bps = (2.0 * df["y5"] - df["y2"] - df["y10"]) * 10_000.0
        return bf_spread_bps.rename("bf_spread_bps")

    @property
    def data(self) -> pd.DataFrame:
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
    ) -> dict:
        """
        Run butterfly at 2% and 10% margin simultaneously.
        The yield curve is built once and reused for both margins.
        Returns {"10pct": ..., "2pct": ...}.
        """
        base = cls(data_path, margin=0.10, initial=initial, start=start, end=end)
        base.build()
        base.run()

        low = cls(data_path, margin=0.02, initial=initial, start=start, end=end)
        low._df = base._df
        low._capital = low._run_engine()
        low._attribution = low._run_attribution()

        return {"10pct": base, "2pct": low}
