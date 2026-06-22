# treasury-curve-rv

**Vectorized analytics framework for DV01-neutral Treasury yield curve relative value trades — P&L attribution, KRD risk, and NSS-based signals across 1983–2024.**

---

## What this is

A Python analytics engine for DV01-neutral curve trades: it prices positions, decomposes P&L into reconciling components, tracks non-parallel risk exposures via KRD, and generates forward-looking carry/rolldown/richness signals — all from a shared codebase that two concrete strategies (2s10s steepener, 2s5s10s butterfly) plug into without modification.

---

## Framework capabilities

### P&L attribution — four-way, reconciling

```
total_P&L = spread_ret + convexity_ret + rolldown_ret + cash_ret + residual
```

The components are computed from first principles, not backed out from total P&L. The residual is typically < 1bp of capital, confirming the decomposition.

The critical implementation detail is the rolldown term: it uses **lagged** NSS parameters to compute `p_rd`, so price appreciation from the bond aging is isolated from price appreciation due to the curve shifting. Using current-period params in the denominator (a common error) conflates rolldown and spread P&L and makes the decomposition non-interpretable.

### KRD-based risk — non-parallel shift tracking

The portfolio has net DV01 ≈ 0 by construction. But the entire economic bet is a **non-parallel** shift. The framework tracks this explicitly:

| Exposure | Interpretation |
|---|---|
| `net_krd_2` | Large positive — full long exposure at the 2y key rate |
| `net_krd_10` | Large negative — full short exposure at the 10y key rate |
| `net_dv01` | ≈ 0 — parallel shift neutralized |

A 75bp twist (2y up, 10y flat) generates P&L proportional to `net_krd_2 × 0.0075`. The DV01 hedge does not touch this.

### Rolling OLS richness signal — correct out-of-sample

`richness_rolling_fit()` (`src/strategies/signals.py`) estimates yield spread vs. NSS parameters BETA0/BETA1/BETA2 using only data strictly before the prediction point. Two implementation details that matter:

1. Regressors are standardized within each training window. BETA2 is occasionally extreme in the Fed dataset (observed: BETA2 = 2374); standardization prevents numerical instability in the OLS.
2. An extrapolation guard (default 5σ) sets the out-of-sample prediction to NaN when the test-point regressor lies too far from the training distribution. This prevents a data quality artifact from generating a spurious entry signal.

The output `richness_signal` is the OLS residual at `t`, computable end-of-day. Use `richness_{t-1}` in live position logic.

### Vectorized P&L engine — no loop over weeks

The engine computes position weight vectors and bond return vectors, then executes a single `np.cumprod()`. No loop over 2,100 weeks. Transaction cost drag and repo spread are additional return vectors, so cost attribution is transparent:

```
gross_return_t = 1 + w_cash × r_cash + sum_i(±w_i/m × r_i)
net_return_t   = gross_return_t − TC_drag_t − repo_drag_t
capital_t      = initial × cumprod(gross_return)
```

---

## Strategy interface

Any DV01-neutral curve trade plugs into the framework by implementing:

```python
class MyCurveTrade:
    def build(self) -> "MyCurveTrade":
        # 1. Load NSS parameters, resample to weekly
        # 2. Compute yields and ZC prices for each leg
        # 3. Compute hedge ratios (DV01-neutral constraint)
        # 4. Compute notional weights w_i and lagged Lw_i
        # self._df must contain: Lp_i, p_rd_i, Lw_i, dd_i, dc_i for each leg i
        return self

    def run(self) -> "MyCurveTrade":
        # 5. Vectorized gross_return = 1 + sum(±Lw_i/margin × r_i) + w_cash × r_cash
        # 6. capital = initial × cumprod(gross_return)
        # 7. Decompose into spread, convexity, rolldown, cash
        return self

    # Standard outputs (all properties, no computation):
    # capital, pnl, attribution, gamma, carry, rolldown, spread, dv01
```

The engine and attribution code are leg-count agnostic. The butterfly was added as a third strategy **without modifying a single line** of `backtest/engine.py` or `backtest/attribution.py`.

---

## Demonstrations

### 2s10s DV01-neutral steepener — `src/strategies/steepener.py`

Long 2y, short 10y. Hedge ratio `hr = DD₁₀/DD₂ ≈ 5`. Rebalanced weekly.

The DV01-neutral hedge ratio creates a roughly 5:1 notional asymmetry because a 10-year bond has approximately five times the dollar duration of a 2-year bond. The position is therefore long a much larger amount of 2-year exposure and short a smaller amount of 10-year exposure. In an upward-sloping yield curve environment, this typically generates positive carry because the higher-yielding 2-year leg dominates the financing cost of the short 10-year leg. Historically, carry was positive in approximately 85% of weeks.

What kills the trade: the steepener is structurally short convexity (`dc₁₀ >> hr × dc₂`). The short 10-year leg contributes substantially more convexity than the long 2-year leg contributes after DV01 scaling. During high-volatility rate regimes (e.g. 2022), convexity drag can overwhelm multiple quarters of accumulated carry. At 50× leverage, this effect becomes particularly severe.

KRD decomposition shows that realized P&L is dominated by non-parallel curve movements (changes in slope), rather than the parallel yield shifts that the DV01 hedge neutralizes.

### 2s5s10s DV01-neutral butterfly — `src/strategies/butterfly.py`

Long 5y center, short 2y and 10y wings. Equal-wing-DV01 constraint: each wing contributes exactly DD₅/2 of dollar duration.

```
hr2  = DD5 / (2 × DD2)   # units of 2y per unit of 5y
hr10 = DD5 / (2 × DD10)  # units of 10y per unit of 5y
Net DV01: +DD5 − DD5/2 − DD5/2 = 0  ✓
```

Key differences from the steepener:
- Net gamma can switch sign (depends on relative wing convexities)
- Carry is curve-shape dependent, not structurally positive
- Directional signal is curvature (2×y5 − y2 − y10), not slope

```python
# Both strategies: identical call pattern
from pathlib import Path
from src.strategies.steepener import Steepener2s10s
from src.strategies.butterfly import Butterfly2s5s10s

steep = Steepener2s10s(Path("data/feds200628.csv"), margin=0.10).build().run()
fly   = Butterfly2s5s10s(Path("data/feds200628.csv"), margin=0.10).build().run()

# Same interface on both:
steep.attribution.tail()    # spread/convexity/rolldown/cash decomposition
fly.attribution.tail()
steep.krd.tail()            # net_krd_2, net_krd_10, net_dv01
```

---

## Extending the framework: adding a 5s30s steepener

To add a DV01-neutral 5s30s steepener, four steps are required. Only steps 1–2 touch the existing codebase; steps 3–4 are new code that follows the existing pattern exactly:

```python
class Steepener5s30s:
    def build(self):
        # Step 1 (~10 lines in curves/construction.py):
        #   add_30y_maturity()  → maturity column at T−30/365
        #   add_30y_yields()    → y30 from NSS evaluation
        # Step 2 (~10 lines in instruments/zero_coupon.py):
        #   add_30y_prices_and_risk()  → p30, dd30, dc30, Lp30, p30rd, p30rd_L
        # Step 3: hedge ratio (mirrors steepener.py exactly)
        #   df["hr30"] = df["dd30"] / df["dd5"]
        #   df["w30"] = df["p30"] / (df["p30"] + df["hr30"] * df["p5"])
        # Step 4: run_steepener() and compute_attribution() run unchanged
        return self
```

The P&L engine and attribution code need zero changes — they operate on the weight and return columns, not on the number of legs.

---

## Methodology

**Data:** Federal Reserve H.15 NSS parameters (Gürkaynak, Sack, Wright 2006). Daily, resampled to weekly (W-Friday, last observation). ~2,100 weeks over 1983–2024.

**Yield model:** NSS parametric yield curve. Six parameters: BETA0 (long-run level), BETA1 (slope), BETA2 (first hump), BETA3 (second hump), TAU1, TAU2. Yields evaluated at exact bond maturities.

**Bond pricing:** Zero-coupon approximation throughout. `P = 1/(1+y)^m`, `DV01 = P × m/(1+y)` per unit face.

**DV01 neutrality:** Hedge ratios computed from current-period DV01s, applied with one-period lag (sizing uses lagged weights `Lw_i`). Net DV01 verified ex-post; residual reflects weekly rebalancing lag and NSS parameter noise.

**Attribution correctness:** Rolldown term uses prior-period NSS parameters to reprice each bond at its rolled-down maturity (`p_rd_L`). This isolates price appreciation from aging vs. price appreciation from curve movement. The residual from this decomposition is the verification: near-zero residual confirms the formula accounts for the full P&L.

**Regime classification** (`src/utils/regimes.py`): Fed cycle (hiking/cutting/hold) from 13-week rolling change in y₇d. Curve regime (steepening/flattening/inverted) from 13-week spread direction. Used in `notebooks/04_risk_analysis.ipynb`.

---

## Repository structure

```
├── data/                       Federal Reserve NSS parameters (feds200628.csv)
├── src/
│   ├── curves/                 NSS model, yield curve construction, resampling
│   ├── instruments/            ZC bond pricing, duration, convexity per leg
│   ├── strategies/             Steepener2s10s, Butterfly2s5s10s, signals module
│   ├── risk/                   VaR, ES, stress scenarios, KRD, convexity drag
│   ├── backtest/               Vectorized P&L engine, attribution, cost models
│   └── utils/                  Data paths, performance metrics, regime classification
├── notebooks/
│   ├── 01_data_exploration.ipynb       NSS parameter quality and coverage
│   ├── 02_yield_curve_analysis.ipynb   Curve dynamics, regime characterization
│   ├── 03_strategy_backtest.ipynb      Capital evolution, cost sensitivity
│   ├── 04_risk_analysis.ipynb          VaR, stress, convexity drag by regime
│   └── 05_return_attribution.ipynb     P&L decomposition across both strategies
├── config/strategy_config.yaml
└── original/                   Preserved original implementation
```

---

## Usage

```python
from pathlib import Path
from src.strategies.steepener import Steepener2s10s

# With explicit cost modeling
strat = Steepener2s10s(
    data_path=Path("data/feds200628.csv"),
    margin=0.10,
    tc_bps=0.25,          # one-way TC per leg
    repo_spread_bps=10.0, # funding spread over y7d
).build().run()

strat.capital.tail()             # gross (no costs)
strat.capital_net.tail()         # after TC and repo drag
strat.attribution.tail()         # spread/convexity/rolldown/cash
strat.krd.tail()                 # net_krd_2, net_krd_10, net_dv01
strat.gamma.tail()               # dollar convexity (negative = short)
strat.convexity_drag(vol_window=52).tail()  # annualized gamma × realized variance
```

```python
from src.strategies.signals import signals_dataframe

# All signals on the steepener DataFrame:
sigs = signals_dataframe(strat.data, margin=0.10)
# Columns: spread_bps, carry_signal, rolldown_signal,
#          carry_rolldown_signal, richness_signal
```

```python
from src.risk.var import var_summary, stress_table
import yaml

with open("config/strategy_config.yaml") as f:
    config = yaml.safe_load(f)

var_summary(strat.pnl, strat.capital)
stress_table(config["risk"]["stress_scenarios"], strat.data, strat.capital, 0.10)
```

---

## Limitations

**Zero-coupon approximation.** A real 10y Treasury has modified duration ~8.5y, not ~10y. ZC assumption overstates 10y duration by 15–18%. Hedge ratios are systematically misspecified; DV01 neutrality is approximate.

**No repo modeling.** All cash earns y₇d. In practice, the long leg is repo-funded at y₇d + spread. A 10bp repo spread at 50x leverage costs ~2.5% p.a. in additional drag. During stressed repo markets (Sep 2019: GCF repo ~10%), the model diverges materially from economic reality.

**No transaction costs by default.** At 50x leverage, 0.25bp one-way TC per leg × 2 legs × 52 rebalances ÷ 2% margin ≈ 13% p.a. drag. The gross strategy return cannot survive this. Cost sensitivity is in `notebooks/03_strategy_backtest.ipynb`.

**No forced deleveraging.** The model never receives a margin call. In 1994, 2013, and 2022, a 50x-levered strategy would have been forced to unwind at the worst levels. `run_deleveraged()` models voluntary risk scaling rules; involuntary liquidation is not modeled.

**No liquidity constraint.** The model assumes unlimited capacity at mid. At 50x on $1M = $50M gross notional, execution requires institutional infrastructure and would leave a visible footprint in on-the-run Treasuries.

---

*Yields modeled as zero-coupon. All results are backtested without transaction costs unless stated. Past performance of any backtest is not indicative of future results.*
