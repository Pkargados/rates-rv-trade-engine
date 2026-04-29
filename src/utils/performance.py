"""
Performance and risk metrics for strategy evaluation.

All functions accept pd.Series of capital values or period returns.
"""
import numpy as np
import pandas as pd


def annualized_return(capital: pd.Series, periods_per_year: int = 52) -> float:
    """Geometric annualized return."""
    n = len(capital)
    if n < 2:
        return float("nan")
    return (capital.iloc[-1] / capital.iloc[0]) ** (periods_per_year / n) - 1.0


def annualized_vol(capital: pd.Series, periods_per_year: int = 52) -> float:
    """Annualized volatility of period returns."""
    returns = capital.pct_change().dropna()
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(capital: pd.Series, periods_per_year: int = 52) -> float:
    """Annualized Sharpe ratio (excess return over zero, no risk-free subtraction)."""
    ann_ret = annualized_return(capital, periods_per_year)
    ann_vol = annualized_vol(capital, periods_per_year)
    return ann_ret / ann_vol if ann_vol > 0 else float("nan")


def max_drawdown(capital: pd.Series) -> float:
    """Maximum drawdown as a negative decimal (e.g., -0.35 = -35%)."""
    roll_max = capital.cummax()
    drawdown = capital / roll_max - 1.0
    return float(drawdown.min())


def drawdown_series(capital: pd.Series) -> pd.Series:
    """Time series of drawdown from peak (values ≤ 0)."""
    return capital / capital.cummax() - 1.0


def calmar_ratio(capital: pd.Series, periods_per_year: int = 52) -> float:
    """Calmar ratio: annualized return / |max drawdown|."""
    ann_ret = annualized_return(capital, periods_per_year)
    mdd = abs(max_drawdown(capital))
    return ann_ret / mdd if mdd > 0 else float("nan")


def performance_table(
    capital: pd.Series,
    label: str = "",
    periods_per_year: int = 52,
) -> pd.Series:
    """
    Single-row performance summary suitable for display or concatenation.

    Returns a pd.Series with human-readable string values.
    """
    ann_ret = annualized_return(capital, periods_per_year)
    ann_vol = annualized_vol(capital, periods_per_year)
    sr = ann_ret / ann_vol if ann_vol > 0 else float("nan")
    mdd = max_drawdown(capital)
    calmar = ann_ret / abs(mdd) if mdd < 0 else float("nan")

    index = ["Ann. Return", "Ann. Vol", "Sharpe", "Max Drawdown", "Calmar"]
    values = [
        f"{ann_ret:.1%}",
        f"{ann_vol:.1%}",
        f"{sr:.2f}",
        f"{mdd:.1%}",
        f"{calmar:.2f}",
    ]
    name = label or capital.name or "Strategy"
    return pd.Series(values, index=index, name=name)


def compare_performance(
    capitals: dict[str, pd.Series],
    periods_per_year: int = 52,
) -> pd.DataFrame:
    """
    Build a performance comparison table from a dict of capital series.

    Args:
        capitals: {"10% margin": series_10pct, "2% margin": series_2pct, ...}

    Returns:
        DataFrame with one column per strategy.
    """
    return pd.concat(
        [
            performance_table(cap, label=label, periods_per_year=periods_per_year)
            for label, cap in capitals.items()
        ],
        axis=1,
    )
