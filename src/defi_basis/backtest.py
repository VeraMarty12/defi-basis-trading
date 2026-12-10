"""Arm construction and the backtest driver shared by every entry point."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from fractal.core.base import BaseStrategy

from . import analytics as A
from .config import ProjectConfig, FundingAwareConfig
from .strategies import (
    BasisParams,
    FundingAwareBasis,
    FundingAwareParams,
    NaiveBasis,
    StaticLeverageBasis,
)

HOURS_PER_YEAR = A.HOURS_PER_YEAR
ARM_NAMES = ("naive", "static", "funding_aware", "lending")
ARM_LABELS = {
    "naive": "Naive basis (fractal baseline)",
    "static": "Static leverage, no rebalancing",
    "funding_aware": "Funding-aware carry (proposed)",
    "lending": "Aave V3 USDC (risk-neutral)",
}


def effective_fees(cfg: ProjectConfig) -> tuple[float, float]:
    """Per-leg fee actually charged: taker fee plus one slippage allowance."""
    slip = cfg.costs.slippage_bps / 1e4
    return cfg.costs.spot_fee + slip, cfg.costs.perp_fee + slip


def _base_params(cfg: ProjectConfig) -> dict:
    spot_fee, perp_fee = effective_fees(cfg)
    return dict(
        MIN_LEVERAGE=cfg.baseline.min_leverage,
        TARGET_LEVERAGE=cfg.baseline.target_leverage,
        MAX_LEVERAGE=cfg.baseline.max_leverage,
        INITIAL_BALANCE=cfg.baseline.initial_balance,
        SPOT_FEE=spot_fee,
        PERP_FEE=perp_fee,
        VENUE_MAX_LEVERAGE=cfg.baseline.venue_max_leverage,
    )


def build_naive(cfg: ProjectConfig) -> BaseStrategy:
    """The library baseline: fractal's fixed-leverage band strategy."""
    return NaiveBasis(params=BasisParams(**_base_params(cfg)))


def build_static(cfg: ProjectConfig) -> BaseStrategy:
    """Fixed static leverage, entered once and never rebalanced."""
    return StaticLeverageBasis(params=BasisParams(**_base_params(cfg)))


def funding_params(cfg: ProjectConfig, **overrides) -> FundingAwareParams:
    spot_fee, perp_fee = effective_fees(cfg)
    p: FundingAwareConfig = cfg.improved
    values = dict(
        MIN_LEVERAGE=max(1.0, p.lev_base - p.band),
        TARGET_LEVERAGE=p.lev_base,
        MAX_LEVERAGE=max(p.lev_top, p.lev_base) + p.band,
        INITIAL_BALANCE=p.initial_balance,
        SPOT_FEE=spot_fee,
        PERP_FEE=perp_fee,
        VENUE_MAX_LEVERAGE=p.venue_max_leverage,
        LOOKBACK_HOURS=p.lookback_hours,
        ENTRY_APR=p.entry_apr,
        EXIT_APR=p.exit_apr,
        LEV_BASE=p.lev_base,
        LEV_TOP=p.lev_top,
        TIER_APR1=p.tier_apr1,
        TIER_APR2=p.tier_apr2,
        TIER_HYSTERESIS=p.tier_hysteresis,
        MIN_TIER_HOLD_H=p.min_tier_hold_h,
        MIN_INVESTED_H=p.min_invested_h,
        MIN_FLAT_H=p.min_flat_h,
        BAND=p.band,
        REBALANCE_COOLDOWN_H=p.rebalance_cooldown_h,
    )
    values.update(overrides)
    return FundingAwareParams(**values)


def build_funding_aware(cfg: ProjectConfig, **overrides) -> BaseStrategy:
    return FundingAwareBasis(params=funding_params(cfg, **overrides))


# --------------------------------------------------------------------- lending arm
@dataclass
class EquityCurveResult:
    """Minimal ``StrategyResult``-shaped object so the lending benchmark uses identical maths."""

    equity: pd.Series
    execution_records: list = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.execution_records is None:
            self.execution_records = []

    def to_dataframe(self) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "HEDGE_positions_0_amount": 0.0,
                "HEDGE_mark_price": 1.0,
                "HEDGE_funding_rate": 0.0,
                "net_balance": self.equity.astype(float).to_numpy(),
            }
        )
        # a real column, like the library's ``StrategyResult.to_dataframe()``: pandas 3 no longer
        # resolves ``set_index("timestamp")`` against the index name
        frame.insert(0, "timestamp", pd.Index(self.equity.index))
        return frame


def lending_result(apy: pd.Series, window: tuple[pd.Timestamp, pd.Timestamp],
                   initial_capital: float) -> EquityCurveResult:
    """Compound a supply APY hourly over the window (no fees, no leverage)."""
    apy = apy.loc[window[0]:window[1]]
    hourly = (1.0 + apy).pow(1.0 / HOURS_PER_YEAR) - 1.0
    equity = initial_capital * (1.0 + hourly).cumprod()
    equity.name = "net_balance"
    return EquityCurveResult(equity=equity)


# ------------------------------------------------------------------ driver
@dataclass
class ArmRun:
    """Everything one arm produced on one window."""

    name: str
    label: str
    result: object
    metrics: A.StrategyMetrics


def run_arms(
    cfg: ProjectConfig,
    observations: Iterable,
    window: tuple[pd.Timestamp, pd.Timestamp],
    apy: pd.Series | None = None,
    budget: float | None = None,
) -> dict[str, ArmRun]:
    """Run every arm on the same observations and evaluate them on ``window``."""
    observations = list(observations)
    initial = budget if budget is not None else cfg.baseline.initial_balance
    builders = {
        "naive": build_naive(cfg),
        "static": build_static(cfg),
        "funding_aware": build_funding_aware(cfg),
    }
    runs: dict[str, ArmRun] = {}
    for name, strategy in builders.items():
        result = strategy.run(observations)
        runs[name] = ArmRun(
            name=name,
            label=ARM_LABELS[name],
            result=result,
            metrics=A.compute_metrics(result, window, initial),
        )
    if apy is not None:
        result = lending_result(apy, window, initial)
        runs["lending"] = ArmRun(
            name="lending",
            label=ARM_LABELS["lending"],
            result=result,
            metrics=A.compute_metrics(result, window, initial),
        )
    return runs


def metrics_frame(runs: Mapping[str, ArmRun], window_name: str) -> pd.DataFrame:
    rows = []
    for name, run in runs.items():
        row = {"window": window_name, "strategy": name, "label": run.label}
        row.update(run.metrics.as_dict())
        rows.append(row)
    return pd.DataFrame(rows)


def equity_frame(runs: Mapping[str, ArmRun], window: tuple[pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
    """Aligned equity curves (net_balance) for plotting."""
    curves = {}
    for name, run in runs.items():
        frame = run.result.to_dataframe().set_index("timestamp")
        curves[name] = frame["net_balance"].loc[window[0]:window[1]]
    return pd.DataFrame(curves)


def window_slice(window: tuple[pd.Timestamp, pd.Timestamp], frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[window[0]:window[1]]
