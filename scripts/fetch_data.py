"""Download and cache every input the study needs.

Usage
-----
    python scripts/fetch_data.py [--config config/base.yaml]

Writes:
    data/fractal_data/...            raw loader CSVs (fractal-defi cache)
    data/lending_apy_<pool>.csv      Aave USDC supply APY history
    results/metrics/data_quality.csv data-quality report per symbol
    results/metrics/windows.json     exact evaluation windows used
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from defi_basis.config import load_config  # noqa: E402
from defi_basis import data as D  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config" / "base.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    D.configure_cache(cfg.data_dir)
    print(f"cache root: {cfg.data_dir}")

    reports = []
    for symbol in cfg.data.symbols:
        md = D.build_market_data(symbol, cfg.data)
        reports.append(md.quality)
        print(f"[{symbol}] {md.quality['rows_used']} bars "
              f"{md.quality['first_bar'][:10]}..{md.quality['last_bar'][:10]} "
              f"funding mean APR {md.quality['funding_mean_apr']:.2%}")

    D.write_data_quality(reports, cfg.metrics_dir)

    apy = D.load_lending_apy(cfg.data)
    print(f"[lending] {cfg.data.lending_pool_label}: {len(apy)} hourly points, "
          f"mean APY {apy.mean():.2%}")

    D.save_json(
        {
            "stress": [cfg.data.start.isoformat(), cfg.data.stress_end.isoformat()],
            "calibration": [cfg.data.stress_end.isoformat(), cfg.data.in_sample_end.isoformat()],
            "out_of_sample": [cfg.data.in_sample_end.isoformat(), cfg.data.end.isoformat()],
        },
        cfg.metrics_dir / "windows.json",
    )
    print("done")


if __name__ == "__main__":
    main()
