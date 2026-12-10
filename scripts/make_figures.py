"""Render every figure of the whitepaper from the saved result artefacts.

    python scripts/make_figures.py

Reads ``results/metrics/*.csv`` and ``summary.json`` (written by
``run_backtest.py`` / ``calibrate.py``) and writes ``results/figures/*.png``.
No backtest is re-run: the figures are a pure function of the artefacts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from defi_basis import plots as P  # noqa: E402
from defi_basis.config import load_config  # noqa: E402


def main() -> None:
    cfg = load_config(ROOT / "config" / "base.yaml")
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    summary_path = cfg.metrics_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    params = summary.get("params", {})
    selected = {
        "entry_apr": float(params.get("ENTRY_APR", cfg.improved.entry_apr)),
        "exit_apr": float(params.get("EXIT_APR", cfg.improved.exit_apr)),
        "lev_top": float(params.get("LEV_TOP", cfg.improved.lev_top)),
    }

    symbols = list(cfg.data.symbols)
    # File numbering matches the figure numbering of the whitepaper.
    figures = [
        ("fig1_calibration.png", lambda p: P.plot_calibration(cfg.metrics_dir, p, selected)),
        ("fig2_equity_oos.png", lambda p: P.plot_equity(cfg.metrics_dir, p, symbols, "out_of_sample")),
        ("fig3_equity_stress.png", lambda p: P.plot_equity(cfg.metrics_dir, p, symbols, "stress")),
        ("fig4_signal_leverage.png", lambda p: P.plot_signal_and_leverage(
            cfg.metrics_dir, p, symbol=symbols[0],
            entry_apr=selected["entry_apr"], exit_apr=selected["exit_apr"])),
    ]
    for name, builder in figures:
        try:
            path = builder(cfg.figures_dir / name)
            print("wrote", path.relative_to(ROOT))
        except FileNotFoundError as exc:  # a figure needs an artefact that is not there yet
            print(f"! skipped {name}: {exc}")

    metrics = pd.read_csv(cfg.metrics_dir / "metrics_all.csv")
    print(metrics.groupby(["window", "strategy"])["sharpe"].median().round(2).to_string())


if __name__ == "__main__":
    main()
