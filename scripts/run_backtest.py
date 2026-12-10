"""End-to-end backtest: every arm, every symbol, three windows.

Windows (see ``config/base.yaml``):
    stress        2022-01-01 .. 2023-12-31   pre-sample stress test (bear market, negative funding)
    calibration   2024-01-01 .. 2025-06-30   in-sample, used only for calibration
    out_of_sample 2025-07-01 .. 2026-12-01   reported performance

Reads the calibrated parameters from ``results/metrics/calibration_best.json``
(falling back to ``config/base.yaml`` when calibration has not been run).

Writes under results/metrics/:
    metrics_all.csv / metrics_<window>.csv   all arms, all symbols
    equity_<symbol>.csv                      hourly equity curves (all arms, all windows)
    leverage_<symbol>.csv                    hourly gross leverage (all arms, all windows)
    funding_apr_monthly.csv                  monthly funding APR per symbol
    attribution_<symbol>.csv                 monthly funding / fees / basis decomposition
    regimes_<symbol>.csv                     per-funding-regime performance
    annual.csv                               year-by-year returns (out-of-sample)
    bootstrap.csv                            block-bootstrap CIs for APY and Sharpe
    summary.json                             headline numbers used by the report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from defi_basis import analytics as A  # noqa: E402
from defi_basis import data as D  # noqa: E402
from defi_basis.backtest import (  # noqa: E402
    ARM_LABELS,
    ArmRun,
    build_funding_aware,
    build_naive,
    build_static,
    lending_result,
    metrics_frame,
)
from defi_basis.config import load_config  # noqa: E402


def selected_params(cfg) -> dict:
    """Calibrated hyper-parameters, or the config defaults if calibration was not run."""
    path = cfg.metrics_dir / "calibration_best.json"
    base = dict(
        LOOKBACK_HOURS=cfg.improved.lookback_hours,
        ENTRY_APR=cfg.improved.entry_apr,
        EXIT_APR=cfg.improved.exit_apr,
        LEV_TOP=cfg.improved.lev_top,
    )
    if not path.exists():
        print("! calibration_best.json not found, using config defaults")
        return base
    payload = json.loads(path.read_text(encoding="utf-8"))
    sel = payload["selected"]
    return dict(
        LOOKBACK_HOURS=int(sel["lookback_hours"]),
        ENTRY_APR=float(sel["entry_apr"]),
        EXIT_APR=float(sel["exit_apr"]),
        LEV_TOP=float(sel["lev_top"]),
    )


def build_runs(cfg, observations, window, apy) -> dict[str, ArmRun]:
    """Run the three strategy arms plus the lending benchmark on one window."""
    runs: dict[str, ArmRun] = {}
    for name, builder in (
        ("naive", build_naive(cfg)),
        ("static", build_static(cfg)),
        ("funding_aware", build_funding_aware(cfg, **selected_params(cfg))),
    ):
        result = builder.run(observations)
        runs[name] = ArmRun(
            name=name,
            label=ARM_LABELS[name],
            result=result,
            metrics=A.compute_metrics(result, window, cfg.baseline.initial_balance),
        )
    lend = lending_result(apy, window, cfg.baseline.initial_balance)
    runs["lending"] = ArmRun(
        name="lending",
        label=ARM_LABELS["lending"],
        result=lend,
        metrics=A.compute_metrics(lend, window, cfg.baseline.initial_balance),
    )
    return runs


def equity_and_leverage(runs, window) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligned equity and gross-leverage curves for plotting."""
    equity, leverage = {}, {}
    for name, run in runs.items():
        frame = run.result.to_dataframe().set_index("timestamp").loc[window[0]:window[1]]
        equity[name] = frame["net_balance"]
        leverage[name] = A.gross_leverage(frame)
    return pd.DataFrame(equity), pd.DataFrame(leverage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config" / "base.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    D.configure_cache(cfg.data_dir)
    for directory in (cfg.metrics_dir, cfg.figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    params = selected_params(cfg)
    print("funding-aware parameters:", params)

    windows = {
        "stress": (pd.Timestamp(cfg.data.start), pd.Timestamp(cfg.data.stress_end)),
        "calibration": (pd.Timestamp(cfg.data.stress_end), pd.Timestamp(cfg.data.in_sample_end)),
        "out_of_sample": (pd.Timestamp(cfg.data.in_sample_end), pd.Timestamp(cfg.data.end)),
    }
    apy = D.load_lending_apy(cfg.data)

    metric_rows, bootstrap_rows, annual_rows, funding_rows = [], [], [], []
    summary: dict = {"params": params, "windows": {}, "costs": cfg.costs.__dict__}

    for symbol in cfg.data.symbols:
        md = D.build_market_data(symbol, cfg.data)
        all_observations = md.observations()
        equity_parts, leverage_parts = {}, {}

        monthly = md.frame["funding_rate"].resample("MS").mean() * A.HOURS_PER_YEAR
        # drop the final, partial calendar month: one day of funding is not a monthly average
        last_month_start = md.frame.index.max().normalize().replace(day=1)
        monthly = monthly[monthly.index < last_month_start]
        monthly.name = symbol
        funding_rows.append(monthly)

        for window_name, window in windows.items():
            observations = [o for o in all_observations
                            if window[0] <= pd.Timestamp(o.timestamp) <= window[1]]
            print(f"[{symbol}] {window_name}: {len(observations)} bars")

            runs = build_runs(cfg, observations, window, apy)
            metric_rows.append(metrics_frame(runs, window_name).assign(symbol=symbol))

            equity, leverage = equity_and_leverage(runs, window)
            equity.columns = [f"{c}__{window_name}" for c in equity.columns]
            leverage.columns = [f"{c}__{window_name}" for c in leverage.columns]
            equity_parts[window_name] = equity
            leverage_parts[window_name] = leverage

            if window_name == "out_of_sample":
                for name in ("naive", "funding_aware"):
                    for statistic in ("apy", "sharpe"):
                        ci = A.bootstrap_ci(runs[name].result, window, statistic=statistic)
                        bootstrap_rows.append({
                            "symbol": symbol, "strategy": name, "statistic": statistic,
                            "estimate": ci.estimate, "lower": ci.lower, "upper": ci.upper,
                            "block_length": ci.block_length, "n_resamples": ci.n_resamples,
                        })
                for name, run in runs.items():
                    annual = A.annual_table(run.result, window, cfg.baseline.initial_balance)
                    annual["symbol"] = symbol
                    annual["strategy"] = name
                    annual_rows.append(annual)

                regimes = A.funding_regimes(md.frame)
                regime_rows = []
                for name, run in runs.items():
                    table = A.regime_metrics(run.result, window, cfg.baseline.initial_balance, regimes)
                    table["symbol"] = symbol
                    table["strategy"] = name
                    regime_rows.append(table)
                pd.concat(regime_rows).to_csv(cfg.metrics_dir / f"regimes_{symbol}.csv", index=False)

                attribution = A.monthly_attribution(runs["funding_aware"].result, window)
                attribution["symbol"] = symbol
                attribution.to_csv(cfg.metrics_dir / f"attribution_{symbol}.csv")

                summary["windows"].setdefault(window_name, {})[symbol] = {
                    row["strategy"]: {
                        key: (float(row[key]) if key not in ("n_trades", "hedge_liquidations") else int(row[key]))
                        for key in ("annualised_return", "sharpe", "sortino", "max_drawdown",
                                    "net_pnl", "fees_paid", "n_trades", "exposure",
                                    "mean_gross_leverage", "hedge_liquidations", "funding_income", "basis_pnl",
                                    "fee_drag", "turnover", "var_95_hourly", "cvar_95_hourly",
                                    "time_in_drawdown", "volatility", "final_equity", "funding_yield_share")
                    }
                    for _, row in metrics_frame(runs, window_name).iterrows()
                }

        equity = pd.concat(equity_parts.values(), axis=1)
        equity.index.name = "timestamp"
        equity.to_csv(cfg.metrics_dir / f"equity_{symbol}.csv")

        leverage = pd.concat(leverage_parts.values(), axis=1)
        leverage.index.name = "timestamp"
        leverage.to_csv(cfg.metrics_dir / f"leverage_{symbol}.csv")

    pd.DataFrame(funding_rows).T.rename_axis("timestamp").to_csv(cfg.metrics_dir / "funding_apr_monthly.csv")

    metrics = pd.concat(metric_rows, ignore_index=True)
    metrics.to_csv(cfg.metrics_dir / "metrics_all.csv", index=False)
    for window_name in windows:
        metrics[metrics.window == window_name].to_csv(
            cfg.metrics_dir / f"metrics_{window_name}.csv", index=False)

    pd.DataFrame(bootstrap_rows).to_csv(cfg.metrics_dir / "bootstrap.csv", index=False)
    if annual_rows:
        pd.concat(annual_rows, ignore_index=True).to_csv(cfg.metrics_dir / "annual.csv", index=False)
    D.save_json(summary, cfg.metrics_dir / "summary.json")

    print("\n=== out-of-sample headline (annualised return / Sharpe / max DD) ===")
    oos = metrics[metrics.window == "out_of_sample"]
    pivot = oos.pivot_table(index="symbol", columns="strategy",
                            values=["annualised_return", "sharpe", "max_drawdown"])
    print(pivot.round(4).to_string())
    print("\nwrote:", cfg.metrics_dir)


if __name__ == "__main__":
    main()
