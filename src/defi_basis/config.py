"""Project-wide configuration objects.

All experiment knobs live here so that a run is fully described by
``config/base.yaml`` plus the entry point that consumes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Config fields that carry a timestamp and must be parsed into aware datetimes.
_DATE_FIELDS = ("start", "stress_end", "in_sample_end", "end")


def _utc(value: str | datetime) -> datetime:
    """Parse an ISO date/datetime string into a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(str(value))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class DataConfig:
    """Market data universe and evaluation windows."""

    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    start: datetime = _utc("2022-01-01")           # full history downloaded (incl. stress window)
    stress_end: datetime = _utc("2024-01-01")      # pre-sample stress test: [start, stress_end)
    in_sample_end: datetime = _utc("2025-07-01")   # calibration window: [stress_end, in_sample_end)
    end: datetime = _utc("2026-12-01")             # out-of-sample window: [in_sample_end, end)
    fidelity: str = "1h"
    # DeFiLlama pool id for Aave V3 USDC supply on Ethereum (risk-neutral yield baseline).
    lending_pool_id: str = "aa70268e-4b52-42bf-a116-608b370f9501"
    lending_pool_label: str = "Aave V3 USDC (Ethereum)"
    # Data hygiene: bars where the spot-perp basis exceeds this many basis points are treated
    # as data errors / halted books and dropped (100 bps = 1%, far outside any real USDT-perp basis).
    max_abs_basis_bps: float = 100.0


@dataclass(frozen=True)
class CostConfig:
    """Execution assumptions, expressed per leg as a fraction of traded notional."""

    spot_fee: float = 0.0010     # Binance spot taker, VIP0, no BNB discount
    perp_fee: float = 0.0005     # Binance USDT-M futures taker, VIP0
    slippage_bps: float = 1.0    # extra per-leg slippage on top of the taker fee


@dataclass(frozen=True)
class BaselineConfig:
    """The library baseline (fractal ``BasisTradingStrategy``) and the static-leverage arm."""

    initial_balance: float = 1_000.0
    target_leverage: float = 3.0
    min_leverage: float = 1.0
    max_leverage: float = 5.0
    venue_max_leverage: float = 10.0   # Hyperliquid-style margin cap of the perp entity


@dataclass(frozen=True)
class FundingAwareConfig:
    """Hyper-parameters of the funding-aware overlay (calibrated on the in-sample window)."""

    initial_balance: float = 1_000.0
    lookback_hours: int = 168
    entry_apr: float = 0.01
    exit_apr: float = -0.03
    lev_base: float = 3.0          # baseline parity: the same target leverage as the library baseline
    lev_top: float = 3.0           # target leverage in the richest carry tier (3.0 = no upsize)
    tier_apr1: float = 0.15        # APR boundary between the base tier and the intermediate tier
    tier_apr2: float = 0.30        # APR boundary of the top tier
    tier_hysteresis: float = 0.01  # APR overshoot required to switch tier
    min_tier_hold_h: int = 168     # no tier switch more often than once a week
    min_invested_h: int = 168      # minimum holding period once the book is open
    min_flat_h: int = 72           # cooldown after an exit before a new entry
    band: float = 2.0              # leverage band half-width around the target (same as the baseline)
    rebalance_cooldown_h: int = 24
    venue_max_leverage: float = 10.0


@dataclass(frozen=True)
class CalibrationGrid:
    """Search space for the in-sample calibration."""

    lookback_hours: tuple[int, ...] = (168, 336)
    entry_apr: tuple[float, ...] = (0.0, 0.01, 0.02)
    exit_apr: tuple[float, ...] = (-0.03, -0.06, -0.10)
    lev_top: tuple[float, ...] = (3.0, 4.0)


@dataclass(frozen=True)
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    improved: FundingAwareConfig = field(default_factory=FundingAwareConfig)
    grid: CalibrationGrid = field(default_factory=CalibrationGrid)

    # ---------------------------------------------------------------- ergonomics
    @property
    def data_dir(self) -> Path:
        return REPO_ROOT / "data"

    @property
    def results_dir(self) -> Path:
        return REPO_ROOT / "results"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    @property
    def metrics_dir(self) -> Path:
        return self.results_dir / "metrics"

    def path(self, *parts: str) -> Path:
        return REPO_ROOT.joinpath(*parts)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the config to plain YAML-friendly types (datetimes -> ISO strings)."""
        raw = asdict(self)
        for key in ("start", "stress_end", "in_sample_end", "end"):
            raw["data"][key] = raw["data"][key].isoformat()
        return raw


def _coerce(cls, payload: dict[str, Any]):
    """Build a frozen dataclass from a dict, converting tuples and datetimes."""
    kwargs: dict[str, Any] = {}
    for name, value in payload.items():
        if name in _DATE_FIELDS:
            kwargs[name] = _utc(value)
        elif name == "symbols":
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load the project config from YAML, falling back to the built-in defaults."""
    if path is None:
        path = REPO_ROOT / "config" / "base.yaml"
    path = Path(path)
    if not path.exists():
        return ProjectConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ProjectConfig(
        data=_coerce(DataConfig, raw.get("data", {})),
        costs=_coerce(CostConfig, raw.get("costs", {})),
        baseline=_coerce(BaselineConfig, raw.get("baseline", {})),
        improved=_coerce(FundingAwareConfig, raw.get("improved", {})),
        grid=_coerce(CalibrationGrid, raw.get("grid", {})),
    )
