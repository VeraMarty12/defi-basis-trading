# defi-basis-trading

**Funding-aware basis trading on BTC, ETH and SOL perpetuals** — a reproducible study of *when* to hold the
spot–perpetual carry trade, built on the [`fractal-defi`](https://pypi.org/project/fractal-defi/1.4.0/) backtesting
engine.

Final project for *Introduction to Blockchain and Decentralized Finance I*. The whitepaper is
[`report/whitepaper.pdf`](report/whitepaper.pdf) (5 pages); every number in it is read from `results/metrics/` at
build time by `scripts/make_report.py`, so the paper cannot drift away from the data.

## The question

A spot–perp basis book is delta-neutral and earns the funding rate. The baseline strategy that ships with
`fractal-defi` (`BasisTradingStrategy`, 3× target leverage, static leverage band) never asks whether the premium is
worth holding: it holds the book in every hour of every year, including the years when funding is *negative* and the
short pays the long.

This project keeps the library's engine, entities, cost model, band rule and liquidation path untouched and replaces
one decision — the target leverage — with a slow, stateful gate driven by trailing realised funding:

* lookback 336 h (two weeks), entry at +2% annualised, exit below −10% annualised;
* minimum 168 h invested, minimum 72 h flat, hysteresis and a 24 h rebalance cool-down;
* a three-rung leverage ladder (3× base, 4× top rung above 15%/30% annualised carry).

## Headline result

Equal-weight portfolio of three 1,000 USD books, Binance hourly data, 2022-01-01 … 2026-12-01:

```
window                     naive baseline        proposed overlay
out of sample (25-07..26-12)   1.56%  Sh 2.92      1.68%  Sh 3.05
stress (22-01..23-12)          0.36%  DD -5.04%    2.96%  DD -0.52%
```

The overlay buys nothing in benign funding — it holds the same book and pays two extra round trips per regime
change — and removes the failure mode that matters. Three alternatives were implemented, measured and **rejected**:
continuous carry-scaled leverage, a fast 24-hour gate (536 trades and 16.5% of capital in fees out of sample), and an
upsize rung that turns out to be inert. See Section 4 of the paper and `results/metrics/ablation.csv`.

## Quickstart

No credentials, no paid data, no API keys. Python 3.11+ (verified on 3.12.6).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/fetch_data.py      # ~130 MB of caches into data/, about 3 minutes
python scripts/calibrate.py       # 36-point grid, in-sample 2022-01 .. 2025-06, about 15 minutes
python scripts/run_backtest.py    # all arms, all windows, bootstrap, about 4 minutes
python scripts/make_figures.py    # the paper's four figures into results/figures/, about 30 seconds
python scripts/make_report.py     # report/whitepaper.html + .pdf, about 10 seconds
```

`make_report.py` renders the PDF through headless Chrome or Edge. Without either, it still writes the HTML: open it
and print to PDF (A4, default margins).

Optional: `python scripts/ablation.py` regenerates the ablation table in Section 4 (about 5 minutes), and
`python -m unittest discover -s tests` runs the 10 analytics unit tests.

## Repository layout

```
config/base.yaml            symbols, windows, costs, baseline and overlay parameters, calibration grid
data/                       download cache (git-ignored) + data/README.md with the sources and cleaning rules
src/defi_basis/
  config.py                 dataclass configs, YAML loading, directory helpers
  data.py                   Binance spot/perp/funding loaders, basis filter, DeFiLlama APY, data-quality report
  strategies.py             NaiveBasis, StaticLeverageBasis, FundingAwareBasis (the overlay)
  backtest.py               arm construction, lending benchmark, run driver
  analytics.py              metrics on a common grid, PnL attribution, block bootstrap, funding regimes
  plots.py                  figure builders: equity, signal and leverage, calibration, plus diagnostics
scripts/
  fetch_data.py             download and cache
  calibrate.py              grid search, writes calibration.csv / calibration_best.json
  run_backtest.py           all arms and windows, writes metrics_all.csv, equity_*.csv, summary.json
  ablation.py               the "what we tried" table
  make_figures.py           figures from artefacts
  make_report.py            the paper: HTML, then PDF
tests/test_analytics.py     metric definitions, drawdown edge cases, liquidation counter, strategy contracts
results/metrics/            every number in the paper (CSV + JSON)
results/figures/            figures as PNG, numbered as in the paper
report/                     whitepaper.html / .pdf
```

## Design notes

* **Windows.** Stress 2022-01 … 2023-12 (bear market, long negative-funding spells), calibration 2022-01 … 2025-06,
  out of sample 2025-07 … 2026-12. The out-of-sample window was never used for any parameter choice.
* **Costs.** 10 bps spot + 5 bps perp taker fees + 1 bp slippage per leg, charged on the traded notional of every
  execution, including rebalances. No gas: both legs are centralised-venue instruments.
* **Data hygiene.** Bars whose spot–perp basis exceeds 1% are dropped as bad prints. Without that filter a single
  misprinted BTC perp close in March 2023 moved the book by 1.4% in one hour and changed the Sharpe ratio.
* **Liquidation is simulated.** The perp entity enforces the venue cap and liquidates the short when maintenance
  margin breaks; the resulting naked spot leg is kept. That is why the "enter once, never rebalance" arm can lose
  more than 50% of capital in one window.

## Data sources

| Series | Source | Endpoint |
|---|---|---|
| Spot hourly close | Binance Spot API | `GET /api/v3/klines` |
| Perp hourly close | Binance USDⓈ-M Futures API | `GET /fapi/v1/klines` |
| Funding rate (8 h events) | Binance USDⓈ-M Futures API | `GET /fapi/v1/fundingRate` |
| Aave V3 USDC supply APY | DefiLlama Yields | `GET https://yields.llama.fi/chart/<pool>` |

The pool is `aa70268e-4b52-42bf-a116-608b370f9501` (Aave V3 USDC, Ethereum); Aave's and Morpho's own APIs answer
`403` from the network this project was developed on. Details in [`data/README.md`](data/README.md).

## Limitations

Single venue, single collateral currency, no order-book depth, flat cost model, capital of 1,000 USD per book. The
gate measures funding that has already happened, so it gives up the first two weeks of every regime change. Exchange
history is revised: re-running the pipeline later reproduces the procedure, not necessarily the last digit of every
number. The full list is Section 10 of the paper.

## License

MIT — see [`LICENSE`](LICENSE). The backtesting engine (`fractal-defi`) belongs to its own authors and is used as a
dependency, not vendored here.
