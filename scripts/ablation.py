"""Ablation of the funding-aware overlay: what was tried, and what it cost.

    python scripts/ablation.py

Writes ``results/metrics/ablation.csv`` with the arms below on the stress and the
out-of-sample window, for every symbol.  It exists so that the "failed attempts"
discussed in the paper are reproducible artefacts rather than anecdotes, and so that
each arm differs from the proposal by exactly one design choice.

Arms
    naive        the library baseline (no gate at all)
    gate_fast    24h lookback, +0% entry / -0% exit, 1h holding floors, +-0.5 band:
                 the naive "act on the signal" version, i.e. what happens if the gate is
                 allowed to follow funding hour by hour (the first implementation)
    gate_3x      the calibrated gate with the leverage ladder held at the baseline 3x
    gate_cal     the calibrated gate as selected (lookback/entry/exit and top rung from
                 results/metrics/calibration_best.json)
    gate_up5     the calibrated gate with the top rung pushed to 5x

Run ``scripts/calibrate.py`` first: gate_cal reads its output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from defi_basis import analytics as A  # noqa: E402
from defi_basis import data as D  # noqa: E402
from defi_basis.backtest import build_funding_aware, build_naive  # noqa: E402
from defi_basis.config import load_config  # noqa: E402

FAST = dict(LOOKBACK_HOURS=24, ENTRY_APR=0.0, EXIT_APR=0.0, LEV_TOP=3.0,
            BAND=0.5, MIN_INVESTED_H=1, MIN_FLAT_H=1, REBALANCE_COOLDOWN_H=0)


def main() -> None:
    cfg = load_config(ROOT / "config" / "base.yaml")
    D.configure_cache(cfg.data_dir)

    best_path = cfg.metrics_dir / "calibration_best.json"
    if not best_path.exists():
        raise SystemExit("run scripts/calibrate.py first: calibration_best.json is missing")
    selected = json.loads(best_path.read_text(encoding="utf-8"))["selected"]
    calibrated = dict(LOOKBACK_HOURS=int(selected["lookback_hours"]),
                      ENTRY_APR=float(selected["entry_apr"]),
                      EXIT_APR=float(selected["exit_apr"]),
                      LEV_TOP=float(selected["lev_top"]))

    arms = {
        "naive": (build_naive, {}),
        "gate_fast": (build_funding_aware, FAST),
        "gate_3x": (build_funding_aware, {**calibrated, "LEV_TOP": 3.0}),
        "gate_cal": (build_funding_aware, calibrated),
        "gate_up5": (build_funding_aware, {**calibrated, "LEV_TOP": 5.0}),
    }

    windows = {
        "stress": (pd.Timestamp(cfg.data.start), pd.Timestamp(cfg.data.stress_end)),
        "out_of_sample": (pd.Timestamp(cfg.data.in_sample_end), pd.Timestamp(cfg.data.end)),
    }

    rows = []
    for symbol in cfg.data.symbols:
        md = D.build_market_data(symbol, cfg.data)
        observations = md.observations()
        for window_name, window in windows.items():
            subset = [o for o in observations
                      if window[0] <= pd.Timestamp(o.timestamp) <= window[1]]
            for arm, (builder, overrides) in arms.items():
                strategy = builder(cfg) if not overrides else builder(cfg, **overrides)
                result = strategy.run(subset)
                m = A.compute_metrics(result, window, cfg.baseline.initial_balance)
                rows.append({
                    "symbol": symbol, "window": window_name, "arm": arm,
                    "annualised_return": m.annualised_return, "sharpe": m.sharpe,
                    "max_drawdown": m.max_drawdown, "net_pnl": m.net_pnl,
                    "funding_income": m.funding_income, "fees_paid": m.fees_paid,
                    "fee_drag": m.fee_drag, "n_trades": m.n_trades,
                    "exposure": m.exposure,
                    "mean_gross_leverage": m.mean_gross_leverage,
                    "hedge_liquidations": m.hedge_liquidations,
                })
        print(f"[{symbol}] done", flush=True)

    table = pd.DataFrame(rows)
    out = cfg.metrics_dir / "ablation.csv"
    table.to_csv(out, index=False)
    print(table.round(4).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
