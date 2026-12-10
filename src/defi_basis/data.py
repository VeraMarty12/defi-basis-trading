"""Market-data acquisition, cleaning and observation building.

Prices and funding rates come from Binance through the *fractal-defi* loaders
(``BinanceSpotPriceLoader`` / ``BinancePriceLoader`` / ``BinanceFundingLoader``),
so the raw bytes, the caching layer and the column conventions are the
library's own.  The risk-neutral lending benchmark comes from the public
DeFiLlama yields endpoint, because the Aave GraphQL loader inside fractal-defi
is capped at a 366-day window while this study needs ~3 years.

Every loader writes its cache under ``$DATA_PATH`` (set by the entry points to
``<repo>/data``), which keeps ``data/`` out of git while making re-runs cheap
and offline-friendly.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

from fractal.core.base import Observation
from fractal.core.entities import HyperliquidGlobalState, UniswapV3SpotGlobalState
from fractal.loaders.base_loader import LoaderType
from fractal.loaders.binance import (
    BinanceFundingLoader,
    BinancePriceLoader,
    BinanceSpotPriceLoader,
)

from .config import DataConfig, REPO_ROOT, _utc

FUNDING_HOURS = {"1h": 24, "1d": 1}


# --------------------------------------------------------------------------- cache
def configure_cache(root: Path | None = None) -> Path:
    """Point the fractal loaders at ``<repo>/data`` (they honour ``DATA_PATH``)."""
    root = Path(root) if root is not None else REPO_ROOT / "data"
    root.mkdir(parents=True, exist_ok=True)
    os.environ["DATA_PATH"] = str(root)
    return root


def _read_or_fetch(loader):
    """Read the loader's CSV cache, fetching from the API only on a miss."""
    try:
        return loader.read()
    except FileNotFoundError:
        return loader.read(with_run=True)


# ------------------------------------------------------------------------ market data
def load_spot_prices(symbol: str, start: datetime, end: datetime, fidelity: str = "1h") -> pd.Series:
    """Binance **spot** klines (``api.binance.com``) — the asset leg of the basis."""
    loader = BinanceSpotPriceLoader(
        symbol, interval=fidelity, loader_type=LoaderType.CSV, start_time=start, end_time=end
    )
    return _read_or_fetch(loader)["price"].rename("spot_price")


def load_perp_prices(symbol: str, start: datetime, end: datetime, fidelity: str = "1h") -> pd.Series:
    """Binance **USDT-M perpetual** klines — the hedge leg of the basis."""
    loader = BinancePriceLoader(
        symbol, interval=fidelity, loader_type=LoaderType.CSV, start_time=start, end_time=end
    )
    return _read_or_fetch(loader)["price"].rename("perp_price")


def load_funding(symbol: str, start: datetime, end: datetime) -> pd.Series:
    """Funding-rate events (every 8h for the majors) as a ``rate`` series."""
    loader = BinanceFundingLoader(
        symbol, loader_type=LoaderType.CSV, start_time=start, end_time=end
    )
    return _read_or_fetch(loader)["rate"].rename("rate")


def funding_apr(rate_per_event: float, events_per_day: int = 3) -> float:
    """Annualise a per-event funding rate (8h events -> 3 per day)."""
    return float(rate_per_event) * events_per_day * 365.0


@dataclass
class MarketData:
    """One symbol's cleaned, analysis-ready panel plus its data-quality report."""

    symbol: str
    frame: pd.DataFrame          # index: UTC hourly, columns: spot_price, perp_price, funding_rate
    quality: dict[str, Any]

    def observations(self) -> list[Observation]:
        """fractal observations: the two legs carry *their own* price series.

        Unlike ``examples/basis/backtest.py`` in the library (which feeds one
        price into both legs and therefore cannot see spot-perp convergence),
        the spot leg sees the spot book and the hedge leg sees the perpetual.
        """
        return [
            Observation(
                timestamp=timestamp,
                states={
                    "SPOT": UniswapV3SpotGlobalState(price=float(row.spot_price)),
                    "HEDGE": HyperliquidGlobalState(
                        mark_price=float(row.perp_price), funding_rate=float(row.funding_rate)
                    ),
                },
            )
            for timestamp, row in self.frame.iterrows()
        ]


def build_market_data(symbol: str, cfg: DataConfig) -> MarketData:
    """Download, join and clean spot/perp/funding for one symbol."""
    spot = load_spot_prices(symbol, cfg.start, cfg.end, cfg.fidelity)
    perp = load_perp_prices(symbol, cfg.start, cfg.end, cfg.fidelity)
    funding = load_funding(symbol, cfg.start, cfg.end)

    raw_rows = len(spot)
    frame = pd.concat([spot, perp], axis=1, join="inner")
    frame = frame[(frame > 0).all(axis=1)]

    # hourly funding: an 8h event lands on the bar it is charged at, the rest of the bars are 0
    funding_hourly = funding.resample(cfg.fidelity).sum().rename("funding_rate")
    frame = frame.join(funding_hourly, how="left")
    frame["funding_rate"] = frame["funding_rate"].fillna(0.0)

    basis_bps = (frame["spot_price"] / frame["perp_price"] - 1.0) * 1e4
    bad_basis = basis_bps.abs() > cfg.max_abs_basis_bps
    dropped_basis = int(bad_basis.sum())

    full_index = pd.date_range(frame.index.min(), frame.index.max(), freq=cfg.fidelity, tz="UTC")
    missing_hours = int(len(full_index.difference(frame.index)))

    frame = frame.loc[~bad_basis].dropna()
    frame = frame[["spot_price", "perp_price", "funding_rate"]]

    per_event = funding[funding != 0.0]
    quality = {
        "symbol": symbol,
        "rows_raw": raw_rows,
        "rows_used": len(frame),
        "first_bar": frame.index.min().isoformat(),
        "last_bar": frame.index.max().isoformat(),
        "missing_hours": missing_hours,
        "dropped_basis_outliers": dropped_basis,
        "funding_events": int(len(funding)),
        "funding_events_nonzero": int(len(per_event)),
        "funding_mean_apr": funding_apr(funding.mean()),
        "funding_share_positive": float((funding > 0).mean()),
        "funding_max_abs_event": float(funding.abs().max()),
        "basis_mean_bps": float(((frame.spot_price / frame.perp_price - 1) * 1e4).mean()),
        "basis_std_bps": float(((frame.spot_price / frame.perp_price - 1) * 1e4).std()),
    }
    return MarketData(symbol=symbol, frame=frame, quality=quality)


# ------------------------------------------------------------------- lending baseline
def load_lending_apy(cfg: DataConfig, cache_dir: Path | None = None) -> pd.Series:
    """Hourly annualised supply APY of a lending pool (risk-neutral yield benchmark).

    Source: public DeFiLlama yields history (``https://yields.llama.fi/chart/<pool>``).
    The series is stored as an annual *effective* APY (0.032 == 3.2%).
    """
    cache_dir = cache_dir or REPO_ROOT / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"lending_apy_{cfg.lending_pool_id}.csv"

    if cache_file.exists():
        series = pd.read_csv(cache_file, index_col=0, parse_dates=True)["apy"]
        series.index = pd.to_datetime(series.index, utc=True)
    else:
        url = f"https://yields.llama.fi/chart/{cfg.lending_pool_id}"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        payload = response.json()
        rows = [{"time": _utc(item["timestamp"]), "apy": float(item["apy"]) / 100.0}
                for item in payload["data"] if item.get("apy") is not None]
        series = pd.DataFrame(rows).set_index("time")["apy"].sort_index()
        series.to_csv(cache_file, header=["apy"])

    series = series.loc[(series.index >= cfg.start) & (series.index <= cfg.end)]
    # daily snapshots -> hourly grid, forward filled (a supply APY does not move hourly anyway)
    hourly = series.resample("1h").ffill().bfill()
    hourly.name = "apy"
    return hourly


# --------------------------------------------------------------------------- helpers
def write_data_quality(reports: Iterable[dict[str, Any]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "data_quality.csv"
    pd.DataFrame(list(reports)).to_csv(path, index=False)
    return path


def save_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
