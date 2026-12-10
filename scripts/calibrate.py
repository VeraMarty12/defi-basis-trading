"""In-sample calibration of the funding-aware overlay.

Searches ``grid`` from ``config/base.yaml`` on the calibration window
(2022-01-01 .. 2025-06-30) for **all three symbols**, then picks the parameter
set that maximises the cross-symbol median Sharpe, subject to sanity filters
(the strategy must actually be invested, and must not blow through a 10%
drawdown on the calibration data).

The window deliberately spans both a negative-carry regime (2022: SOL funding
about -20% APR) and a rich one (2024), so that the exit gate is *identified*
rather than assumed.

Writes:
    results/metrics/calibration.csv        every grid point, every symbol
    results/metrics/calibration_best.json  the selected parameter set + scores
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from defi_basis import analytics as A  # noqa: E402
from defi_basis.backtest import build_funding_aware, funding_params  # noqa: E402
from defi_basis.config import load_config  # noqa: E402
from defi_basis import data as D  # noqa: E402

MIN_EXPOSURE = 0.25
MAX_DRAWDOWN = 0.10


def grid_points(cfg) -> list[dict]:
    g = cfg.grid
    keys = ("lookback_hours", "entry_apr", "exit_apr", "lev_top")
    out = []
    for values in itertools.product(g.lookback_hours, g.entry_apr, g.exit_apr, g.lev_top):
        out.append(dict(zip(keys, values)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config" / "base.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    D.configure_cache(cfg.data_dir)
    # Calibration uses the *whole* in-sample period, 2022-01 .. 2025-06: it contains both a
    # negative-carry regime (2022) and a rich-carry one (2024), so the exit gate is identified
    # from data instead of being assumed.  The out-of-sample window stays untouched.
    window = (pd.Timestamp(cfg.data.start), pd.Timestamp(cfg.data.in_sample_end))

    # observations are built once per symbol; the grid loop only re-runs the engine
    panels = {}
    for symbol in cfg.data.symbols:
        md = D.build_market_data(symbol, cfg.data)
        frame = md.frame.loc[window[0]:window[1]]
        panels[symbol] = md.observations() if len(frame) == len(md.frame) else [
            o for o in md.observations() if window[0] <= pd.Timestamp(o.timestamp) <= window[1]
        ]
        print(f"[{symbol}] calibration bars: {len(panels[symbol])}")

    points = grid_points(cfg)
    print(f"grid points: {len(points)} x {len(panels)} symbols")

    rows = []
    started = time.time()
    for i, point in enumerate(points, start=1):
        overrides = dict(
            LOOKBACK_HOURS=int(point["lookback_hours"]),
            ENTRY_APR=float(point["entry_apr"]),
            EXIT_APR=float(point["exit_apr"]),
            LEV_TOP=float(point["lev_top"]),
        )
        for symbol, observations in panels.items():
            strategy = build_funding_aware(cfg, **overrides)
            result = strategy.run(observations)
            metrics = A.compute_metrics(result, window, cfg.improved.initial_balance)
            row = dict(point)
            row.update(symbol=symbol)
            row.update(
                sharpe=metrics.sharpe,
                annualised_return=metrics.annualised_return,
                max_drawdown=metrics.max_drawdown,
                fees_paid=metrics.fees_paid,
                fee_drag=metrics.fee_drag,
                exposure=metrics.exposure,
                n_trades=metrics.n_trades,
                mean_gross_leverage=metrics.mean_gross_leverage,
                hedge_liquidations=metrics.hedge_liquidations,
                funding_income=metrics.funding_income,
                net_pnl=metrics.net_pnl,
            )
            rows.append(row)
        if i % 6 == 0 or i == len(points):
            print(f"  {i}/{len(points)} points, {time.time() - started:.0f}s elapsed", flush=True)

    table = pd.DataFrame(rows)
    cfg.metrics_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.metrics_dir / "calibration.csv", index=False)

    grouped = table.groupby(["lookback_hours", "entry_apr", "exit_apr", "lev_top"]).agg(
        median_sharpe=("sharpe", "median"),
        median_return=("annualised_return", "median"),
        median_drawdown=("max_drawdown", "median"),
        median_exposure=("exposure", "median"),
        median_fee_drag=("fee_drag", "median"),
        total_trades=("n_trades", "sum"),
    ).reset_index()

    feasible = grouped[(grouped.median_exposure >= MIN_EXPOSURE) & (grouped.median_drawdown > -MAX_DRAWDOWN)]
    pool = feasible if len(feasible) else grouped
    best = pool.sort_values(["median_sharpe", "median_return"], ascending=False).iloc[0]
    key_cols = ["lookback_hours", "entry_apr", "exit_apr", "lev_top"]
    selected = {k: (int(best[k]) if k == "lookback_hours" else float(best[k])) for k in key_cols}

    payload = {
        "selected": selected,
        "score": {
            "median_sharpe": float(best.median_sharpe),
            "median_return": float(best.median_return),
            "median_drawdown": float(best.median_drawdown),
            "median_exposure": float(best.median_exposure),
            "median_fee_drag": float(best.median_fee_drag),
        },
        "filters": {"min_exposure": MIN_EXPOSURE, "max_drawdown": MAX_DRAWDOWN},
        "n_grid_points": len(points),
        "n_feasible": int(len(feasible)),
        "window": [window[0].isoformat(), window[1].isoformat()],
        "symbols": list(cfg.data.symbols),
    }
    D.save_json(payload, cfg.metrics_dir / "calibration_best.json")

    print("\nselected:", selected)
    print("score:", payload["score"])
    print(f"feasible grid points: {len(feasible)}/{len(grouped)}")
    # snapshot of the calibration config used, for the record
    print(pd.Series(funding_params(cfg, **{
        "LOOKBACK_HOURS": selected["lookback_hours"],
        "ENTRY_APR": selected["entry_apr"],
        "EXIT_APR": selected["exit_apr"],
        "LEV_TOP": selected["lev_top"],
    }).__dict__).to_string())


if __name__ == "__main__":
    main()
