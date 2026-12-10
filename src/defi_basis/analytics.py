"""Metrics, PnL decomposition, regime split and bootstrap inference.

The library already ships ``StrategyResult.get_metrics()`` (accumulated return,
linear APY, Sharpe, max drawdown, fees, turnover ...).  This module keeps those
conventions but recomputes the numbers from the equity curve so that

* returns are normalised by the **initial capital** (the funding-aware arm sits
  partly in cash, so ``net_balance[0]`` is not always the natural denominator);
* every arm is measured on exactly the same hourly grid and window;
* funding income, fees and the residual "basis" PnL are separated, which is what
  the paper's attribution table needs.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np
import pandas as pd

from fractal.core.base.strategy.bootstrap import block_bootstrap

HOURS_PER_YEAR = 365 * 24


@dataclass
class StrategyMetrics:
    """Head-line performance and risk statistics for one arm on one window."""

    initial_capital: float
    final_equity: float
    net_pnl: float
    total_return: float
    annualised_return: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    var_95_hourly: float
    cvar_95_hourly: float
    time_in_drawdown: float
    fees_paid: float
    fee_drag: float
    turnover: float
    n_trades: int
    exposure: float
    funding_income: float
    basis_pnl: float
    mean_gross_leverage: float
    hedge_liquidations: int
    funding_yield_share: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _annualised_return(equity: pd.Series, initial: float) -> float:
    hours = max(len(equity), 1)
    years = hours / HOURS_PER_YEAR
    if years <= 0 or initial <= 0:
        return 0.0
    growth = equity.iloc[-1] / initial
    if growth <= 0:
        return -1.0
    return float(growth ** (1.0 / years) - 1.0)


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float((equity / peak - 1.0).min())


def funding_cashflow(frame: pd.DataFrame) -> pd.Series:
    """Funding actually paid/received by the perp leg, per bar.

    The library's ``HyperliquidEntity`` settles ``size * mark_price * funding_rate``
    each bar (positive rate: the short receives).  Recomputing it here keeps the
    attribution independent from the equity bookkeeping.
    """
    size = frame["HEDGE_positions_0_amount"].fillna(0.0)
    mark = frame["HEDGE_mark_price"]
    rate = frame["HEDGE_funding_rate"].fillna(0.0)
    return -(size * mark * rate)


def gross_leverage(frame: pd.DataFrame) -> pd.Series:
    """Perp notional over total equity (the book's risk dial)."""
    size = frame["HEDGE_positions_0_amount"].fillna(0.0).abs()
    perp_notional = size * frame["HEDGE_mark_price"]
    equity = frame["net_balance"].replace(0.0, np.nan)
    return (perp_notional / equity).fillna(0.0)


def _hedge_liquidations(frame: pd.DataFrame) -> int:
    """Count bars where a funded short was wiped out by the venue.

    A liquidation shows up as hedge collateral dropping to zero while a position
    was open on the previous bar.  It is the failure mode that a higher leverage
    target can buy, so every arm reports it explicitly.
    """
    if "HEDGE_balance" not in frame.columns:
        return 0
    balance = frame["HEDGE_balance"].fillna(0.0)
    size = frame["HEDGE_positions_0_amount"].fillna(0.0).abs()
    was_funded = (balance.shift(1).fillna(0.0) > 1e-6) & (size.shift(1).fillna(0.0) > 1e-12)
    now_empty = balance <= 1e-9
    return int((was_funded & now_empty).sum())


def compute_metrics(
    result,
    window: tuple[pd.Timestamp, pd.Timestamp],
    initial_capital: float,
) -> StrategyMetrics:
    """Build :class:`StrategyMetrics` for one strategy result on one window."""
    frame = result.to_dataframe().set_index("timestamp")
    frame = frame.loc[window[0]:window[1]]
    if frame.empty:
        raise ValueError(f"empty window {window}")

    equity = frame["net_balance"].astype(float)
    returns = equity.pct_change().dropna()
    returns = returns[np.isfinite(returns)]
    initial = float(initial_capital)

    ann_ret = _annualised_return(equity, initial)
    vol = float(returns.std() * np.sqrt(HOURS_PER_YEAR)) if len(returns) > 1 else 0.0
    sharpe = float(returns.mean() / returns.std() * np.sqrt(HOURS_PER_YEAR)) if returns.std() > 0 else 0.0
    downside = returns[returns < 0]
    sortino = (
        float(returns.mean() / downside.std() * np.sqrt(HOURS_PER_YEAR))
        if len(downside) > 1 and downside.std() > 0 else 0.0
    )
    mdd = max_drawdown(equity)
    peak = equity.cummax()
    time_in_dd = float((equity < peak).mean())
    var95 = float(-returns.quantile(0.05))
    tail = returns.nsmallest(max(1, int(np.ceil(0.05 * len(returns)))))
    cvar95 = float(-tail.mean())

    records = [r for r in (result.execution_records or []) if window[0] <= pd.Timestamp(r.timestamp) <= window[1]]
    fees = float(sum(r.fee_paid for r in records))
    traded = float(sum(r.traded_notional for r in records))
    mean_nav = float(equity.mean())

    funding = float(funding_cashflow(frame).sum())
    net_pnl = float(equity.iloc[-1] - initial)
    basis_pnl = float(net_pnl - funding + fees)  # convergence + mark mismatch, net of nothing else
    lev = gross_leverage(frame)
    liquidations = _hedge_liquidations(frame)

    return StrategyMetrics(
        initial_capital=initial,
        final_equity=float(equity.iloc[-1]),
        net_pnl=net_pnl,
        total_return=float(equity.iloc[-1] / initial - 1.0),
        annualised_return=ann_ret,
        volatility=vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=mdd,
        calmar=float(ann_ret / abs(mdd)) if mdd < 0 else 0.0,
        var_95_hourly=var95,
        cvar_95_hourly=cvar95,
        time_in_drawdown=time_in_dd,
        fees_paid=fees,
        fee_drag=float(fees / initial),
        turnover=float(traded / mean_nav) if mean_nav else 0.0,
        n_trades=int(len(records)),
        exposure=float((lev > 1e-9).mean()),
        funding_income=funding,
        basis_pnl=basis_pnl,
        mean_gross_leverage=float(lev.mean()),
        hedge_liquidations=liquidations,
        funding_yield_share=float(funding / initial) if initial else 0.0,
    )


def bootstrap_ci(
    result,
    window: tuple[pd.Timestamp, pd.Timestamp],
    statistic: str = "apy",
    n_resamples: int = 2000,
    seed: int = 7,
):
    """Block-bootstrap confidence interval on daily returns (moving-block, 7-day blocks)."""
    frame = result.to_dataframe().set_index("timestamp").loc[window[0]:window[1]]
    daily = frame["net_balance"].resample("1D").last().pct_change().dropna()
    daily = daily[np.isfinite(daily)]
    if statistic == "apy":

        def stat(r: np.ndarray) -> float:
            return float((1.0 + r).prod() ** (365.0 / max(len(r), 1)) - 1.0)
    else:

        def stat(r: np.ndarray) -> float:
            return float(r.mean() / r.std() * np.sqrt(365.0)) if r.std() > 0 else 0.0

    ci = block_bootstrap(daily.to_numpy(dtype=float), statistic=stat,
                         block_lengths=(7, 14, 28), n_resamples=n_resamples, seed=seed)
    return ci


# --------------------------------------------------------------------- attribution
def monthly_attribution(result, window: tuple[pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
    """Funding / fees / basis PnL per calendar month."""
    frame = result.to_dataframe().set_index("timestamp").loc[window[0]:window[1]]
    funding = funding_cashflow(frame)
    equity = frame["net_balance"]
    out = pd.DataFrame({"funding": funding.resample("MS").sum()})
    fees = pd.DataFrame(
        [(pd.Timestamp(r.timestamp), r.fee_paid) for r in (result.execution_records or [])],
        columns=["timestamp", "fee"],
    ).set_index("timestamp") if result.execution_records else pd.DataFrame(columns=["fee"])
    out["fees"] = fees["fee"].resample("MS").sum() if not fees.empty else 0.0
    out["fees"] = out["fees"].fillna(0.0)
    pnl = equity.resample("MS").last().diff()
    pnl.iloc[0] = equity.resample("MS").last().iloc[0] - float(equity.iloc[0])
    out["net_pnl"] = pnl
    out["basis"] = out["net_pnl"] - out["funding"] + out["fees"]
    return out


# ------------------------------------------------------------------------- regimes
def funding_regimes(frame: pd.DataFrame, lookback_hours: int = 720) -> pd.Series:
    """Classify each bar by trailing (30-day) realised funding APR.

    ``high`` >= 10% APR, ``mid`` 3-10%, ``low`` < 3% -- the thresholds a desk would
    use to decide whether the carry is worth the margin.
    """
    apr = frame["funding_rate"].rolling(lookback_hours, min_periods=24).sum() / lookback_hours * HOURS_PER_YEAR
    labels = pd.Series("low", index=apr.index, dtype=object)
    labels[apr >= 0.03] = "mid"
    labels[apr >= 0.10] = "high"
    return labels


def regime_metrics(result, window, initial_capital: float, regimes: pd.Series) -> pd.DataFrame:
    """Decompose a window into funding regimes and report per-regime performance."""
    frame = result.to_dataframe().set_index("timestamp").loc[window[0]:window[1]]
    equity = frame["net_balance"]
    labels = regimes.reindex(frame.index).ffill().fillna("low")
    rows = []
    for label in ("high", "mid", "low"):
        mask = (labels == label).to_numpy()
        if mask.sum() < 24:
            continue
        sub = equity[mask]
        rets = sub.pct_change().dropna()
        rows.append(
            {
                "regime": label,
                "hours": int(mask.sum()),
                "hours_share": float(mask.mean()),
                "return": float(sub.iloc[-1] / sub.iloc[0] - 1.0),
                "sharpe": float(rets.mean() / rets.std() * np.sqrt(HOURS_PER_YEAR)) if rets.std() > 0 else 0.0,
                "max_drawdown": max_drawdown(sub),
                "mean_leverage": float(gross_leverage(frame)[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------ helpers
def metrics_table(items: Iterable[tuple[str, str, StrategyMetrics]]) -> pd.DataFrame:
    """Flatten ``(window, strategy, metrics)`` triples into a tidy table."""
    rows = []
    for window, strategy, metrics in items:
        row = {"window": window, "strategy": strategy}
        row.update(metrics.as_dict())
        rows.append(row)
    return pd.DataFrame(rows)


def annual_table(result, window, initial_capital: float) -> pd.DataFrame:
    """Year-by-year returns and Sharpe, useful for the regime discussion."""
    frame = result.to_dataframe().set_index("timestamp").loc[window[0]:window[1]]
    equity = frame["net_balance"]
    rows = []
    for year, sub in equity.groupby(equity.index.year):
        rets = sub.pct_change().dropna()
        start_equity = equity[equity.index.year == year - 1].iloc[-1] if (equity.index.year == year - 1).any() else initial_capital
        rows.append(
            {
                "year": int(year),
                "return": float(sub.iloc[-1] / start_equity - 1.0),
                "sharpe": float(rets.mean() / rets.std() * np.sqrt(HOURS_PER_YEAR)) if rets.std() > 0 else 0.0,
                "max_drawdown": max_drawdown(sub),
            }
        )
    return pd.DataFrame(rows)
