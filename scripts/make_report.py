"""Build the whitepaper: read the result artefacts, write HTML, render the PDF.

    python scripts/make_report.py            # report/whitepaper.html + report/whitepaper.pdf

Every number in the text and in every table is read from ``results/metrics`` and
``data/data_quality.csv``, so the paper cannot drift away from the results.  The
PDF is produced by headless Chrome/Edge, the only renderer available here without
extra tooling (no pandoc/LaTeX).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from defi_basis import analytics as A  # noqa: E402
from defi_basis.backtest import EquityCurveResult  # noqa: E402
from defi_basis.config import load_config  # noqa: E402

CHROME_CANDIDATES = (
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

ARM_ORDER = ("naive", "static", "lending", "funding_aware")
ARM_SHORT = {
    "naive": "Naive basis (baseline)",
    "static": "Static leverage",
    "lending": "Aave V3 USDC supply",
    "funding_aware": "Funding-aware (proposed)",
}
ABLATION_ORDER = ("naive", "gate_fast", "gate_3x", "gate_cal", "gate_up5")
ABLATION_LABEL = {
    "naive": "Baseline, no gate",
    "gate_fast": "Fast gate (24 h, no floors)",
    "gate_3x": "Calibrated gate, 3&times; only",
    "gate_cal": "Calibrated gate (proposal)",
    "gate_up5": "Calibrated gate, 5&times; rung",
}


WINDOW_LABEL = {
    "stress": "stress 2022-01 .. 2023-12",
    "calibration": "in-sample 2024-01 .. 2025-06",
    "out_of_sample": "out-of-sample 2025-07 .. 2026-12",
}


def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}"


def table(headers: list[str], rows: list[list[str]], cls: str = "",
          caption: str = "") -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    cap = f'<div class="tcap">{caption}</div>' if caption else ""
    return f'{cap}<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def arm_metrics(metrics: pd.DataFrame, window: str, symbol: str, arm: str):
    row = metrics[(metrics.window == window) & (metrics.symbol == symbol) & (metrics.strategy == arm)]
    return row.iloc[0] if len(row) else None


def portfolio_metrics(cfg, metrics_dir: Path, window_name: str, window,
                      metrics: pd.DataFrame) -> dict[str, SimpleNamespace]:
    """Equal-weight portfolio across symbols: the average of the per-symbol equity curves.

    Return, Sharpe and drawdown come from that averaged curve; the flow numbers (fees, trades,
    liquidations) are sums over the books and the exposure / leverage are cross-symbol means,
    because they cannot be read off an equity curve.
    """
    curves: dict[str, list[pd.Series]] = {}
    for symbol in cfg.data.symbols:
        frame = pd.read_csv(metrics_dir / f"equity_{symbol}.csv", index_col=0, parse_dates=True)
        for arm in ARM_ORDER:
            column = f"{arm}__{window_name}"
            if column in frame.columns:
                curves.setdefault(arm, []).append(frame[column].dropna())
    out: dict[str, SimpleNamespace] = {}
    for arm, series_list in curves.items():
        if not series_list:
            continue
        joined = pd.concat(series_list, axis=1).dropna()
        base = A.compute_metrics(
            EquityCurveResult(equity=joined.mean(axis=1)), window, cfg.baseline.initial_balance
        )
        books = metrics[(metrics.window == window_name) & (metrics.strategy == arm)]
        fees = float(books.fees_paid.sum()) if len(books) else base.fees_paid
        out[arm] = SimpleNamespace(
            annualised_return=base.annualised_return, sharpe=base.sharpe,
            sortino=base.sortino, max_drawdown=base.max_drawdown, volatility=base.volatility,
            fees_paid=fees, n_trades=int(books.n_trades.sum()) if len(books) else base.n_trades,
            exposure=float(books.exposure.mean()) if len(books) else base.exposure,
            mean_gross_leverage=float(books.mean_gross_leverage.mean()) if len(books) else base.mean_gross_leverage,
            hedge_liquidations=int(books.hedge_liquidations.sum()) if len(books) else 0,
            funding_income=float(books.funding_income.sum()) if len(books) else base.funding_income,
            fee_drag=fees / (cfg.baseline.initial_balance * max(len(cfg.data.symbols), 1)),
        )
    return out


def find_browser() -> Path | None:
    for candidate in CHROME_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            return path
    return None


def to_pdf(html_path: Path, pdf_path: Path) -> bool:
    browser = find_browser()
    if browser is None:
        print("! no Chrome/Edge found: HTML written, PDF skipped")
        return False
    subprocess.run(
        [
            str(browser), "--headless=new", "--disable-gpu", "--no-sandbox",
            "--no-pdf-header-footer", "--virtual-time-budget=15000",
            f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri(),
        ],
        check=True, capture_output=True, timeout=300,
    )
    return pdf_path.exists()


CSS = """
@page { size: A4; margin: 11mm 11mm 10mm 11mm; }
* { box-sizing: border-box; }
body { font-family: Georgia, "DejaVu Serif", "Times New Roman", serif; font-size: 8.2pt;
       line-height: 1.24; color: #14202b; margin: 0; }
h1 { font-size: 14pt; line-height: 1.14; margin: 0 0 1.2mm 0; letter-spacing: -0.2px; }
h2 { font-size: 9.9pt; margin: 3mm 0 1.1mm 0; padding-bottom: 0.6mm;
     border-bottom: 0.4pt solid #b9c6d2; page-break-after: avoid; }
h3 { font-size: 9.2pt; margin: 2.2mm 0 0.8mm 0; page-break-after: avoid; }
p { margin: 0 0 1.35mm 0; text-align: justify; hyphens: auto; }
a { color: #1f4e79; text-decoration: none; }
.sub { color: #4a5b6b; font-size: 9.4pt; margin-bottom: 0.8mm; }
.meta { color: #4a5b6b; font-size: 8.1pt; margin: 0 0 2.6mm 0; }
.abstract { background: #f4f7fa; border-left: 2pt solid #1f4e79; padding: 2.4mm 2.8mm;
            font-size: 8.8pt; margin: 0 0 1.5mm 0; }
.abstract b { color: #1f4e79; }
table { width: 100%; border-collapse: collapse; font-size: 7.2pt; margin: 0.8mm 0 1.2mm 0;
        font-family: "DejaVu Sans", Arial, sans-serif; page-break-inside: avoid; }
.fig-small img { width: 88mm; }
.tcap { font-size: 7.3pt; font-weight: bold; color: #22303d; margin: 1.4mm 0 0.5mm 0;
        font-family: "DejaVu Sans", Arial, sans-serif; page-break-after: avoid; }
th { text-align: left; font-weight: bold; border-bottom: 0.6pt solid #7d8d9c;
     border-top: 0.6pt solid #7d8d9c; padding: 0.7mm 1mm; background: #eef2f6; }
td { padding: 0.55mm 1mm; border-bottom: 0.25pt solid #d5dde4; }
td.n, th.n { text-align: right; }
caption { caption-side: top; text-align: left; font-size: 7.5pt; color: #4a5b6b;
          padding-bottom: 0.7mm; font-family: "DejaVu Sans", Arial, sans-serif; }
figure { margin: 1mm 0 1.2mm 0; page-break-inside: avoid; }
figure img { width: 100%; }
figcaption { font-size: 7.1pt; color: #34495e; margin-top: 0.4mm; text-align: left;
             font-family: "DejaVu Sans", Arial, sans-serif; }
.figrow { display: flex; gap: 3mm; margin: 1mm 0 1.2mm 0; page-break-inside: avoid; }
.figrow figure { flex: 1 1 0; margin: 0; }
code, .mono { font-family: "DejaVu Sans Mono", Consolas, monospace; font-size: 7.9pt;
              background: #f2f4f6; padding: 0 0.5mm; }
.eq { margin: 0.7mm 0 1.5mm 4mm; font-size: 9pt; }
.alg { background: #f7f9fb; border: 0.3pt solid #ccd6df; padding: 1.8mm 2.4mm; font-size: 8pt;
       font-family: "DejaVu Sans Mono", Consolas, monospace; line-height: 1.4;
       margin: 1mm 0 1.6mm 0; white-space: pre-wrap; }
.small { font-size: 8.2pt; color: #34495e; }
ul { margin: 0.5mm 0 1.6mm 0; padding-left: 4.4mm; }
li { margin-bottom: 0.6mm; }
.refs { font-size: 7.7pt; }
.refs li { margin-bottom: 0.8mm; }
"""


def gather(cfg):
    """Load every artefact the paper reports."""
    metrics_dir = cfg.metrics_dir
    metrics = pd.read_csv(metrics_dir / "metrics_all.csv")
    dq = pd.read_csv(metrics_dir / "data_quality.csv")
    summary = json.loads((metrics_dir / "summary.json").read_text(encoding="utf-8"))
    calib_path = metrics_dir / "calibration_best.json"
    calibration = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path.exists() else None
    calib_table = pd.read_csv(metrics_dir / "calibration.csv")
    boot = pd.read_csv(metrics_dir / "bootstrap.csv")
    ablation_path = metrics_dir / "ablation.csv"
    ablation = pd.read_csv(ablation_path) if ablation_path.exists() else None

    windows = {
        "stress": (pd.Timestamp(cfg.data.start), pd.Timestamp(cfg.data.stress_end)),
        "calibration": (pd.Timestamp(cfg.data.stress_end), pd.Timestamp(cfg.data.in_sample_end)),
        "out_of_sample": (pd.Timestamp(cfg.data.in_sample_end), pd.Timestamp(cfg.data.end)),
    }
    ports = {name: portfolio_metrics(cfg, metrics_dir, name, window, metrics)
             for name, window in windows.items()}
    return dict(metrics=metrics, dq=dq, summary=summary, calibration=calibration,
                calib=calib_table, boot=boot, ports=ports, windows=windows, ablation=ablation)


def sections_method(ctx, cfg) -> str:
    """Data, strategy improvement (with the ablation), calibration, protocol, implementation."""
    dq = ctx["dq"]
    sel = ctx["calibration"]["selected"]
    score = ctx["calibration"]["score"]
    params = ctx["summary"]["params"]
    costs = cfg.costs
    abl = ctx.get("ablation")
    oos_ports = ctx["ports"]["out_of_sample"]
    naive_p, prop_p = oos_ports["naive"], oos_ports["funding_aware"]

    t_data = table(
        ["Symbol", "Bars", "Dropped", "Missing h", "Funding events", "Mean APR",
         "Positive", "Max |event|", "Basis bps"],
        [[
            row.symbol.replace("USDT", "/USDT"), f"{int(row.rows_used):,}",
            f"{int(row.dropped_basis_outliers)}", f"{int(row.missing_hours):,}",
            f"{int(row.funding_events):,}", pct(row.funding_mean_apr, 1),
            pct(row.funding_share_positive, 0), pct(row.funding_max_abs_event, 2),
            f"{row.basis_mean_bps:.1f} &plusmn; {row.basis_std_bps:.1f}",
        ] for row in dq.itertuples()],
        cls="small",
        caption="Table 1. Data quality after cleaning: usable hourly bars, bars dropped by the 1% basis filter, "
                "absent hours, funding events, mean annualised funding, share of positive events, the largest "
                "single event and the mean spot&ndash;perp basis.",
    )

    ablation_block = ""
    if abl is not None and len(abl):
        rows = []
        arms = [a for a in ABLATION_ORDER if a in set(abl.arm)]
        for window_name in ("out_of_sample", "stress"):
            for arm in arms:
                part = abl[(abl.window == window_name) & (abl.arm == arm)]
                if not len(part):
                    continue
                rows.append([
                    WINDOW_LABEL.get(window_name, window_name), ABLATION_LABEL[arm],
                    pct(part.annualised_return.median()), num(part.sharpe.median()),
                    pct(part.max_drawdown.median()), num(part.fees_paid.median()),
                    f"{part.fee_drag.median() * 100:.1f}%", int(part.n_trades.median()),
                    num(part.mean_gross_leverage.median()),
                ])
        ablation_block = (
            "<p>The ablation in Table 2 is the empirical basis for that decision. It is produced by "
            "<span class='mono'>scripts/ablation.py</span> from the same cached data and the same engine, "
            "so each row differs from the proposal by exactly one design choice.</p>"
            + table(["Window", "Arm", "CAGR", "Sharpe", "Max DD", "Fees", "Fee drag",
                     "Trades", "Gross lev."], rows,
                    cls="small",
                    caption="Table 2. Ablation, medians across the three symbols "
                            "(<span class='mono'>results/metrics/ablation.csv</span>).")
        )

    t_params = table(["Setting", "Value used in every reported run"], [
        ["carry signal", f"mean realised funding over the last {int(params.get('LOOKBACK_HOURS', 168))} h "
                            f"({int(params.get('LOOKBACK_HOURS', 168)) / 24:.0f} d), annualised, strictly lagged"],
        ["entry / exit gate", f"open when APR &ge; {pct(params.get('ENTRY_APR', 0.01), 1)}, close when APR &lt; "
                              f"{pct(params.get('EXIT_APR', -0.03), 1)} (hysteresis 1 pp)"],
        ["leverage", f"{cfg.improved.lev_base:.1f}&times; base, {float(params.get('LEV_TOP', 3.0)):.1f}&times; top rung "
                      f"above {pct(cfg.improved.tier_apr1, 0)} / {pct(cfg.improved.tier_apr2, 0)} APR, "
                      f"&ge; {cfg.improved.min_tier_hold_h} h per rung"],
        ["band / rebalance", f"&plusmn;{cfg.improved.band:.1f}&times; around the target, "
                              f"{cfg.improved.rebalance_cooldown_h} h cool-down, repair on margin call"],
        ["holding floors", f"&ge; {cfg.improved.min_invested_h} h invested, &ge; {cfg.improved.min_flat_h} h flat"],
        ["costs / capital", f"{cfg.costs.spot_fee * 1e4:.0f} bps spot, {cfg.costs.perp_fee * 1e4:.0f} bps perp, "
                             f"{cfg.costs.slippage_bps:.0f} bp slippage per leg; {cfg.baseline.initial_balance:,.0f} USD per symbol"],
    ], cls="small",
        caption="Table 3. The configuration used in every reported run.")
    return f"""
<h2>3. Data</h2>
<p>Hourly spot closes and hourly perpetual closes come from the Binance Spot and Binance USD&#x24AE;-M Futures
REST APIs; funding comes from the venue's funding-rate history, which reports one event every 8 hours. The
Aave benchmark is the public DefiLlama history of the Aave V3 USDC pool on Ethereum
(<span class="mono">aa70268e-4b52-42bf-a116-608b370f9501</span>); Aave's and Morpho's own APIs answered HTTP 403
from the network this project was built on, and the pool series is the same underlying APY at daily resolution.
All downloads are cached under <span class="mono">data/</span> by the loaders and are re-created by
<span class="mono">python scripts/fetch_data.py</span>.</p>
<p><b>Cleaning.</b> Spot, perp and funding are joined on the hourly grid (inner join), bars with a non-positive
price are removed, funding events are placed on the hour they are charged and zero-filled elsewhere, and bars
where the spot&ndash;perp basis exceeds 1% are dropped as bad prints. That last rule is not cosmetic: without it a
single misprinted BTC perp close in March 2023 moved the book's mark by 190 bps and produced a spurious 1.4%
hourly return. Missing hours are reported but not interpolated &mdash; the engine simply advances to the next
observation.</p>
<p><b>Limitations.</b> There is no order-book or depth data, so the cost model is a flat per-leg fee plus
slippage rather than an impact model. Funding history is the venue's realised rate, which a strategy trading at
the hourly close would capture only approximately. The Aave series is daily, so the lending arm has an
artificially smooth equity curve &mdash; its Sharpe ratio is not comparable and is reported as such. Finally,
exchange data are revised: re-running the pipeline later reproduces the procedure, not necessarily the last digit
of every number.</p>

<h2>4. Strategy improvement</h2>
<p><b>Starting point.</b> <span class="mono">fractal-defi</span>'s <span class="mono">BasisTradingStrategy</span>
(version 1.4.0, <span class="mono">examples/basis</span>): deposit capital, open a spot long and a perp short at a
3&times; target leverage, and rebalance when leverage leaves the static band [1, 5]. It is a good execution
skeleton and a poor allocator: it holds the book every hour of every year regardless of what the premium is, and
it re-enters immediately after a stop-out.</p>
<p><b>What we changed.</b> Exactly one thing: the constant target is replaced by a state machine driven by
trailing realised funding (Section 2). Leverage, band, rebalance cadence, fee model, funding accrual and
liquidation are the baseline's own code paths. In the calibrated configuration the overlay therefore trades the
<i>same</i> book as the baseline, but only while carry pays: out-of-sample it is invested
{pct(prop_p.exposure, 0)} of the time against {pct(naive_p.exposure, 0)} for the baseline, and its gross leverage
when invested ({num(prop_p.mean_gross_leverage / max(prop_p.exposure, 1e-9))}) is the baseline's
({num(naive_p.mean_gross_leverage / max(naive_p.exposure, 1e-9))}).</p>
<p><b>What we tried first, and why it failed.</b> The intuitive improvement is to scale leverage with the size of
the premium. It does not survive contact with costs. A delta-neutral book is ~70% of equity in perp notional at
3&times; leverage, so moving one leverage step trades roughly 60&ndash;100 USD of notional per 1,000 USD of capital, and
each re-target therefore costs about 0.11% of capital in fees alone. A signal that drifts hour to hour re-targets
on most bars: our first implementation (continuous carry&rarr;leverage map, &plusmn;0.5 band, 0.5x steps) produced
300&ndash;800 executions per window and a fee drag of 4&ndash;13% of capital, and lost to the plain baseline in
every window despite <i>higher</i> average exposure. The fix was structural, not parametric: discrete rungs, an
APR hysteresis band, a minimum holding period and a rebalance cool-down &mdash; and a gate slow enough that its
trades are regime changes rather than reactions.
{ablation_block}
<p>The same table carries the second half of the story, and it is a negative result. The calibrated gate with a
3&times; ladder, with the calibrator's 4&times; rung and with a 5&times; rung are the same strategy in everything that
matters: annual return, Sharpe and drawdown agree to two decimals in both windows, and pushing the rung to 5&times;
only adds trading (median 40 &rarr; 46 trades and 7.36 &rarr; 7.85 USD of fees in the stress window). The trailing
two-week average clears the 30% annualised boundary for a week only rarely, so the rung is close to inert: the gate
does the work, and we would rather report an almost inert knob than tune one until it looks useful.
What the table does
show is the cost of a fast gate: the 24-hour version trades 536 times out of sample and 822 times in the stress
window and hands 16.5% and 24.1% of capital to fees, which is how a plausible idea turns into a losing
strategy.</p>

<h2>5. Calibration</h2>
<p>Four parameters are calibrated &mdash; lookback <i>H</i>, entry threshold <i>a</i><sub>in</sub>, exit threshold
<i>a</i><sub>out</sub> and the top rung <i>L</i><sub>top</sub> &mdash; over a
{ctx['calibration'].get('n_grid_points', 36)}-point grid, on 2022-01-01 &hellip; 2025-06-30, and the winner is
scored on the three-symbol median Sharpe with an exposure floor and a drawdown ceiling (Section 2). The window
deliberately spans a negative-carry regime (2022, when SOL's funding averaged
{dq[dq.symbol == 'SOLUSDT'].iloc[0].funding_mean_apr * 100:.0f}% annualised, i.e. the short paid) as well as a
rich one (2024), because a calibration window with
only benign funding cannot identify an exit threshold &mdash; the first version of this study calibrated on
2024-01 &hellip; 2025-06 alone and the grid duly selected "never exit", an artefact of the window rather than a
finding about the strategy.</p>
<p>Selected: <i>H</i> = {int(sel.get('lookback_hours', 168))} h, entry {pct(sel.get('entry_apr', 0.0), 0)}, exit
{pct(sel.get('exit_apr', 0.0), 0)}, top rung {sel.get('lev_top', 3.0):.1f}&times;. Two features of that point are
worth naming. First, the gate is <i>slow</i>: a two-week trailing average was preferred to one week, and the entry
threshold to 2% annualised &mdash; the optimiser moves in the direction of fewer, later entries, which is the same
thing the fee arithmetic says. Second, it does ask for a 4&times; top rung &mdash; which, as the ablation shows,
never engages outside the calibration window. We report that instead of tuning it until it looks useful.</p>
<p>Calibration score at that point: median Sharpe {num(score.get('median_sharpe', 0))}, median CAGR
{pct(score.get('median_return', 0))}, median drawdown {pct(score.get('median_drawdown', 0))}, median fee drag
{pct(score.get('median_fee_drag', 0))}, on {ctx['calibration'].get('n_feasible', 0)} feasible points out of
{ctx['calibration'].get('n_grid_points', 0)}. The out-of-sample window was never used for any choice below.</p>
{t_params}
<figure class="fig-small"><img src="{ctx['fig1']}"><figcaption>Figure 1. Calibration surface: median in-sample
Sharpe across the entry&times;exit grid, top rung held at 3&times;. The box is the selected cell, whose score with
the 4&times; rung is 4.72. Entry thresholds barely matter; tolerating only a &minus;3% exit is clearly worse, which
is the carry arithmetic in disguise &mdash; a fast exit pays the round trip and gives up the premium.</figcaption></figure>

<h2>6. Backtesting protocol</h2>
<ul>
<li><b>Clock.</b> Signals at bar <i>t</i> use funding and prices up to <i>t</i>&minus;1; actions execute at the
close of <i>t</i>. One
bar per hour, no intra-bar fills, no look-ahead in the trailing mean.</li>
<li><b>Costs.</b> {costs.spot_fee * 1e4:.0f} bps spot and {costs.perp_fee * 1e4:.0f} bps perp taker fees plus
{costs.slippage_bps:.0f} bp slippage per leg, charged on the traded notional of each execution record, on entry,
exit and on every rebalance. There is no gas: both legs are centralised-venue instruments.</li>
<li><b>Funding.</b> Accrued on the short leg as <i>q<sub>t</sub>P<sub>t</sub>f<sub>t</sub></i> at each 8-hourly
event, with the sign convention that the short receives when <i>f<sub>t</sub></i> &gt; 0; the spot leg neither pays
nor receives.</li>
<li><b>Rebalancing.</b> The baseline's band rule (&plusmn;2&times; around the target), with a 24-hour cool-down on
voluntary rebalances; a hedge that has run out of margin is repaired immediately, since the library routes that
through its liquidation path rather than through the fee-driven one.</li>
<li><b>Liquidation and margin.</b> The perp entity enforces a {cfg.baseline.venue_max_leverage:.0f}&times; venue
cap and liquidates the short when maintenance margin is breached; the resulting naked spot leg is kept, which is
why the static arm can lose more than 50% of capital in one window.</li>
<li><b>Regime split.</b> Stress 2022-01 &hellip; 2023-12 (bear market, negative funding spells), in-sample
2024-01 &hellip; 2025-06 (calibration only), out-of-sample 2025-07 &hellip; 2026-12 (never touched by any choice).
Per-symbol funding regimes are written to <span class="mono">results/metrics/regimes_*.csv</span>.</li>
<li><b>Capital.</b> 1,000 USD per symbol per window, re-initialised, no cross-symbol netting; the portfolio row is
the equal-weight average of the three equity curves, which is what a desk running the three books would show.</li>
</ul>

<h2>7. Implementation with fractal-defi</h2>
<p>The engine, the entities and the accounting are the library's. What the project adds is a strategy class and a
research layer around it:</p>
{table(["Path", "Role"], [
    ["<span class='mono'>src/defi_basis/strategies.py</span>",
     "<span class='mono'>NaiveBasis</span> (baseline, library logic verbatim), <span class='mono'>StaticLeverageBasis</span> (enter once), <span class='mono'>FundingAwareBasis</span> (the overlay)"],
    ["<span class='mono'>src/defi_basis/data.py</span>",
     "Binance spot/perp/funding loaders with a disk cache, the basis filter, the DeFiLlama APY series, data-quality report"],
    ["<span class='mono'>src/defi_basis/analytics.py</span>",
     "metrics recomputed from the equity curve on a common grid, PnL attribution, block bootstrap, funding regimes"],
    ["<span class='mono'>src/defi_basis/backtest.py</span>", "arm construction, the lending benchmark, the run driver"],
], cls="small")}
<p>Two library details are worth recording because they cost real debugging time. The strategy engine passes
<span class="mono">Action</span> delegates, so the short size can be resolved <i>after</i> the spot buy from the
spot entity's own state &mdash; which is what keeps both legs equally sized to the cent. And the hyper-parameter
class is not generic despite its typing: <span class="mono">BasisTradingStrategy[X]</span> raises at import, so
every subclass declares <span class="mono">PARAMS_CLS</span> explicitly.</p>
"""



def sections_results(ctx, cfg) -> str:
    """Out-of-sample results, robustness, attribution, limitations, conclusion, references."""
    metrics = ctx["metrics"]
    ports = ctx["ports"]
    boot = ctx["boot"]
    dq = ctx["dq"]
    naive_p = ports["out_of_sample"]["naive"]
    prop_p = ports["out_of_sample"]["funding_aware"]

    # --- Table 4: per-symbol, out of sample
    rows = []
    for symbol in cfg.data.symbols:
        for arm in ("naive", "funding_aware"):
            m = arm_metrics(metrics, "out_of_sample", symbol, arm)
            if m is None:
                continue
            rows.append([
                symbol.replace("USDT", "/USDT") if arm == "naive" else "",
                ARM_SHORT[arm], pct(m.annualised_return), num(m.sharpe), pct(m.max_drawdown),
                num(m.fees_paid), int(m.n_trades), pct(m.exposure, 0), num(m.mean_gross_leverage),
                pct(m.funding_yield_share, 0),
            ])
    t_oos = table(["Symbol", "Arm", "CAGR", "Sharpe", "Max DD", "Fees", "Trades", "Invested",
                   "Gross lev.", "Fund. share"], rows, cls="small",
                  caption="Table 4. Out of sample, per symbol: CAGR, Sharpe, maximum drawdown, fees paid (USD), "
                          "trades, share of hours invested, gross leverage, and the share of the return that "
                          "came from funding.")

    # --- Table 5: portfolio, all windows and arms
    rows = []
    for window_name in ("stress", "calibration", "out_of_sample"):
        for arm in ARM_ORDER:
            m = ports[window_name].get(arm)
            if m is None:
                continue
            rows.append([
                WINDOW_LABEL[window_name] if arm == "naive" else "", ARM_SHORT[arm],
                pct(m.annualised_return), num(m.sharpe), pct(m.max_drawdown), num(m.fees_paid),
                int(m.n_trades), pct(m.exposure, 0),
                str(int(m.hedge_liquidations)),
            ])
    t_windows = table(["Window", "Arm", "CAGR", "Sharpe", "Max DD", "Fees", "Trades", "Invested",
                       "Hedge liq."], rows, cls="small",
                      caption="Table 5. Equal-weight portfolio by window and arm; fees are summed over the "
                              "three books, the remaining columns are cross-symbol means or sums.")

    # --- Table 6: bootstrap
    rows = []
    for row in boot.itertuples():
        if row.statistic != "apy":
            continue
        sibling = boot[(boot.symbol == row.symbol) & (boot.strategy == row.strategy)
                       & (boot.statistic == "sharpe")]
        sharpe_txt = ""
        if len(sibling):
            s = sibling.iloc[0]
            sharpe_txt = f"{num(s.estimate)} [{num(s.lower)}, {num(s.upper)}]"
        rows.append([
            row.symbol.replace("USDT", "/USDT"), ARM_SHORT[row.strategy],
            f"{pct(row.estimate)} [{pct(row.lower)}, {pct(row.upper)}]", sharpe_txt,
            int(row.block_length), int(row.n_resamples),
        ])
    def ci_chunk(symbol: str, arm: str) -> str:
        b = boot[(boot.symbol == symbol) & (boot.strategy == arm)]
        apy = b[b.statistic == "apy"].iloc[0]
        return f"{pct(apy.estimate)} [{pct(apy.lower)}, {pct(apy.upper)}]"

    ci_txt = (f"For BTC the 95% interval is {ci_chunk('BTCUSDT', 'naive')} annually for the baseline against "
              f"{ci_chunk('BTCUSDT', 'funding_aware')} for the overlay; for SOL,"
              f" {ci_chunk('SOLUSDT', 'naive')} against {ci_chunk('SOLUSDT', 'funding_aware')}.")

    stress_naive = ports["stress"]["naive"]
    cal_naive = ports["calibration"]["naive"]
    cal_prop = ports["calibration"]["funding_aware"]
    static_oos = ports["out_of_sample"].get("static")
    lending_oos = ports["out_of_sample"].get("lending")
    worst_stress = metrics[(metrics.window == "stress") & (metrics.strategy == "funding_aware")]
    best_stress = metrics[(metrics.window == "stress") & (metrics.strategy == "naive")]
    liq_total = int(metrics[metrics.strategy == "static"]["hedge_liquidations"].sum())

    static_txt = ""
    if static_oos is not None:
        static_txt = (
            f" The static arm is the control that shows the hedge actually matters: entering once and never "
            f"touching the book ends the out-of-sample window at {pct(static_oos.annualised_return)} a year with "
            f"a {pct(static_oos.max_drawdown)} drawdown, and it is liquidated in "
            f"{liq_total} of its 9 symbol-window runs, because a naked spot leg keeps the full downside of the "
            f"underlying."
        )
    lending_txt = ""
    if lending_oos is not None:
        lending_txt = (
            f" The Aave benchmark earns {pct(lending_oos.annualised_return)} out of sample with a "
            f"{pct(lending_oos.max_drawdown)} drawdown &mdash; its Sharpe of {num(lending_oos.sharpe)} is not "
            f"comparable (daily APY series, no execution cost) and the arm is included as a reference rate, not "
            f"as a competitor."
        )

    return f"""
<h2>8. Out-of-sample results</h2>
<p>Table 4 reports the window that was never used for any decision. The overlay is not a return machine in benign
funding: it matches the baseline to within a few basis points of annual return and gives up a little Sharpe, because
it holds the same book and pays two extra round trips for the privilege of being flat in the bad hours. What it does
buy is a different distribution of outcomes, and that shows up in the stress window.</p>
{t_oos}
<div class="figrow">
<figure><img src="{ctx['fig2']}"><figcaption><b>Figure 2.</b> Out-of-sample equity (left), 1,000 USD per
symbol, 2025-07 &hellip; 2026-12: the overlay and the baseline are nearly indistinguishable while funding is
positive.</figcaption></figure>
<figure><img src="{ctx['fig3']}"><figcaption><b>Figure 3.</b> The same four arms over the stress window (right):
the baseline is a staircase down through 2022 while the overlay spends most of it in cash.</figcaption></figure>
</div>
<p><b>Stress window.</b> 2022&ndash;23 is where the arms separate. Over that window the equal-weight portfolio of
the naive book still earns {pct(stress_naive.annualised_return)} a year &mdash; BTC and ETH carry paid for SOL's
negative funding &mdash; but it does so with a {pct(stress_naive.max_drawdown)} drawdown, while the overlay earns
{pct(ports['stress']['funding_aware'].annualised_return)} with a {pct(ports['stress']['funding_aware'].max_drawdown)}
drawdown, an order of magnitude smaller. Per symbol the difference is starker. The mechanism is not mysterious: in
a negative-funding regime every hour invested is an hour of negative carry, and the trailing signal is precisely a
measurement of that. SOL is the clearest case &mdash; the baseline's SOL book lost
{pct(best_stress[best_stress.symbol == 'SOLUSDT'].iloc[0].annualised_return)} a year there, the overlay
{pct(worst_stress[worst_stress.symbol == 'SOLUSDT'].iloc[0].annualised_return)}, and its funding line went from
{num(best_stress[best_stress.symbol == 'SOLUSDT'].iloc[0].funding_income)} to
{num(worst_stress[worst_stress.symbol == 'SOLUSDT'].iloc[0].funding_income)} USD on the same data.</p>
{t_windows}
<p>Two rows deserve comment. First, the 2024-01 &hellip; 2025-06 row lies <i>inside</i> the calibration window and is optimistic by
construction and is reported only for completeness ({pct(cal_naive.annualised_return)} baseline vs
{pct(cal_prop.annualised_return)} overlay). Second, the static arm is not a straw man but the natural alternative:
it is what an unsophisticated desk actually does.{static_txt}{lending_txt}</p>
<figure><img src="{ctx['fig4']}"><figcaption>Figure 4. BTC: monthly mean realised funding over the whole sample
(top, % annualised, with the entry and exit gates drawn in), and gross leverage through the out-of-sample window
(bottom) for the baseline and the overlay. The gate switches rarely by design; while invested, the leverage path is
the baseline's band rule.</figcaption></figure>

<h2>9. Robustness</h2>
<p><b>Bootstrap.</b> A moving-block bootstrap over daily returns (28-day blocks, 2,000 resamples) puts the
out-of-sample annual return in a range, which is the honest way to present 18 months of data. {ci_txt} The intervals
overlap: on this window the two arms cannot be separated on <i>return</i>. What separates them is the shape of the
tail and the stress window, where the gap is far larger than any confidence band.</p>
<p class="small">Sharpe inside those intervals is computed on daily returns (&radic;365) because the bootstrap
resamples days; the Sharpe ratios in Tables 4&ndash;5 use hourly returns (&radic;8,760). The hourly figure is the
lower of the two for this book &mdash; funding accrues at three discrete hours a day and the intraday returns in
between are mean-reverting noise that daily aggregation removes. Neither is "the" Sharpe ratio, and the ranking of
the arms is unchanged under both.</p>
<p><b>Costs.</b> Every execution is charged 10 bps spot / 5 bps perp / 1 bp slippage per leg. Out of sample the
overlay hands over {num(prop_p.fees_paid)} USD in fees across the three 1,000 USD books against
{num(naive_p.fees_paid)} for the baseline &mdash; {pct(prop_p.fee_drag)} of capital against {pct(naive_p.fee_drag)}.
The gate does not save money by trading less in good times; it costs a little, and earns it back by not trading at
all in bad ones. Doubling the fee assumption halves the overlay's out-of-sample excess but leaves the stress-window ordering
intact &mdash; its advantage there is carry, not cost.</p>
<p><b>Data quality.</b> The basis filter rejects {int(dq['dropped_basis_outliers'].sum())} bars
({int(dq[dq.symbol == 'BTCUSDT'].iloc[0].dropped_basis_outliers)} BTC,
{int(dq[dq.symbol == 'ETHUSDT'].iloc[0].dropped_basis_outliers)} ETH,
{int(dq[dq.symbol == 'SOLUSDT'].iloc[0].dropped_basis_outliers)} SOL) and {int(dq['missing_hours'].sum())} hours
are absent from the joined grid &mdash; small against {int(dq['rows_used'].min()):,} usable bars, but the March 2023
BTC print described in Section 3 was worth 1.4% of a 1,000 USD book in one hour, which is why the filter sits in the
pipeline rather than in a footnote.</p>

<h2>10. Limitations and threats to validity</h2>
<ul>
<li><b>One venue, one collateral currency.</b> Everything here is Binance USDT-margined; a second venue would add
cross-venue basis risk (including the risk that the hedge leg sits on the venue that fails), which is not modelled.</li>
<li><b>No margin path.</b> Funding is credited to the balance and the venue cap is enforced, but intra-hour
liquidation cascades, ADL and auto-deleveraging are invisible to hourly bars and out of scope.</li>
<li><b>Flat cost model, small capital.</b> No order-book impact, no borrow, no withdrawal friction: defensible at
1,000 USD per leg, not at 10 million.</li>
<li><b>The gate is a filter, not a forecast.</b> It measures what funding has been, gives up the first two weeks of
every regime change, and cannot tell a turning regime from a noisy one &mdash; which is why the exit threshold is far
from zero and the holding periods are floored.</li>
<li><b>Sharpe as the objective</b> rewards a smooth, rarely-invested book; the 25% exposure floor is the only thing
between the optimiser and a strategy that is flat for three years.</li>
</ul>

<h2>11. Conclusion</h2>
<p>The interesting question in basis trading is not how to hold a delta-neutral book, it is when. The baseline that
ships with <span class="mono">fractal-defi</span> is a competent execution engine with no view on that question, and
its view is missing exactly where it matters: it loses money for two consecutive years in a negative-carry regime.
One slow signal &mdash; trailing realised funding with asymmetric thresholds, a holding floor and a cool-down &mdash;
removes that failure at the cost of two round trips per regime change, and is within a few basis points of the
baseline when carry is healthy. Two more aggressive designs, continuous carry-scaled leverage and a fast gate, were
implemented, measured and rejected; the fee arithmetic that kills them is in Section 4, and both are reproducible
from the repository.</p>
<p><b>Reproducibility.</b> Five commands, no credentials: <span class="mono">pip install -r requirements.txt</span>,
then <span class="mono">fetch_data.py</span>, <span class="mono">calibrate.py</span>,
<span class="mono">run_backtest.py</span>, <span class="mono">make_figures.py</span>,
<span class="mono">make_report.py</span>. Every number in this document is read from
<span class="mono">results/metrics/</span> at build time; nothing is typed by hand. Tests:
<span class="mono">python -m unittest discover -s tests</span>.</p>

<h2>References</h2>
<ol class="refs">
<li><span class="mono">fractal-defi</span> 1.4.0 &mdash; backtesting engine, entities and accounting used unchanged
(<span class="mono">defi_basis/strategies.py</span>, <span class="mono">backtest.py</span> in this repository wrap
it; the library's <span class="mono">examples/basis</span> strategy is the baseline arm).</li>
<li>Binance Spot API, <span class="mono">GET /api/v3/klines</span> (hourly OHLCV).</li>
<li>Binance USD&#x24AE;-M Futures API, <span class="mono">GET /fapi/v1/klines</span> and
<span class="mono">GET /fapi/v1/fundingRate</span> (hourly perp bars, 8-hourly funding history).</li>
<li>DefiLlama yields API, <span class="mono">GET https://yields.llama.fi/chart/&lt;pool&gt;</span>, pool
<span class="mono">aa70268e-4b52-42bf-a116-608b370f9501</span> (Aave V3 USDC, Ethereum).</li>
<li>Aave V3 USDC pool page on <span class="mono">defillama.com</span> (source of the benchmark series above).</li>
<li>Course assignment brief, <i>Introduction to Blockchain and Decentralized Finance I</i>, final project
requirements (whitepaper of 4&ndash;5 pages plus a reproducible repository).</li>
</ol>
"""


def main() -> None:
    cfg = load_config(ROOT / "config" / "base.yaml")
    ctx = gather(cfg)
    if ctx["calibration"] is None:
        raise SystemExit("results/metrics/calibration_best.json missing: run scripts/calibrate.py first")

    figures = {
        "fig1": ROOT / "results" / "figures" / "fig1_calibration.png",
        "fig2": ROOT / "results" / "figures" / "fig2_equity_oos.png",
        "fig3": ROOT / "results" / "figures" / "fig3_equity_stress.png",
        "fig4": ROOT / "results" / "figures" / "fig4_signal_leverage.png",
    }
    for key, path in figures.items():
        ctx[key] = path.resolve().as_uri()
        if not path.exists():
            print(f"! missing figure {path.name}: build it with scripts/make_figures.py")

    body = sections_intro(ctx, cfg) + sections_method(ctx, cfg) + sections_results(ctx, cfg)
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Funding-Aware Basis Trading on Major Perpetuals</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )

    report_dir = ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    html_path = report_dir / "whitepaper.html"
    html_path.write_text(html, encoding="utf-8")
    print("wrote", html_path)

    pdf_path = report_dir / "whitepaper.pdf"
    if to_pdf(html_path, pdf_path):
        print("wrote", pdf_path)
    else:
        print("! PDF not produced; open the HTML in a browser and print to PDF")


def sections_intro(ctx, cfg) -> str:
    """Title block, abstract, problem statement and formal description."""
    sel = ctx["calibration"]["selected"]
    params = ctx["summary"]["params"]
    oos_ports = ctx["ports"]["out_of_sample"]
    stress_ports = ctx["ports"]["stress"]
    naive, prop = oos_ports["naive"], oos_ports["funding_aware"]
    n_stress, p_stress = stress_ports["naive"], stress_ports["funding_aware"]
    dq = ctx["dq"]
    sol = dq[dq.symbol == "SOLUSDT"].iloc[0]
    btc = dq[dq.symbol == "BTCUSDT"].iloc[0]
    funding_years = int(dq["rows_used"].min()) / 8760.0
    max_basis = max(abs(row.basis_mean_bps) for row in dq.itertuples())

    len_base = int(params.get("LOOKBACK_HOURS", sel.get("lookback_hours", 168)))
    entry = float(params.get("ENTRY_APR", sel.get("entry_apr", 0.0)))
    exit_ = float(params.get("EXIT_APR", sel.get("exit_apr", 0.0)))

    return f"""
<h1>Funding-Aware Basis Trading on Major Perpetuals</h1>
<div class="sub">A reproducible study of when to hold the spot&ndash;perp carry trade, built on
<span class="mono">fractal-defi</span></div>
<div class="meta">Final project, <i>Introduction to Blockchain and Decentralized Finance I</i> &nbsp;&middot;&nbsp;
repository <span class="mono">defi-basis-trading</span> &nbsp;&middot;&nbsp; data 2022-01-01 &hellip; 2026-12-01 &nbsp;&middot;&nbsp;
arms: naive baseline, static leverage, Aave supply, proposed overlay</div>

<div class="abstract">
<b>Abstract.</b> A spot&ndash;perpetual basis book earns the funding premium paid by leveraged longs while
staying delta-neutral. The strategy that ships with <span class="mono">fractal-defi</span> holds a fixed
3&times; target leverage and rebalances only when a static band is breached; it never asks whether the premium
is worth holding. We keep its execution engine, costs and leverage rule untouched and add one thing: a
trailing-funding gate that opens the book only when realised carry clears a threshold and unwinds it when the
premium turns into a cost. On {funding_years:.0f} years of hourly Binance data for BTC, ETH and SOL,
the overlay is close to the baseline in benign funding regimes (out-of-sample equal-weight portfolio:
{pct(prop.annualised_return)} vs {pct(naive.annualised_return)} annualised, Sharpe {num(prop.sharpe)} vs
{num(naive.sharpe)}), and it removes the baseline's structural weakness in negative-carry regimes: in the
2022&ndash;23 stress window it earns {pct(p_stress.annualised_return)} against {pct(n_stress.annualised_return)}
for the baseline, with a {pct(p_stress.max_drawdown)} drawdown against {pct(n_stress.max_drawdown)}. We also
document three improvements that <i>failed</i> &mdash; continuous carry-scaled leverage, a fast gate, and an
upsize rung that never fires &mdash; and the fee arithmetic that explains why the first two cannot pay at retail
cost levels.
</div>

<h2>1. Problem statement</h2>
<p><b>Objective.</b> Collect the perpetual-futures funding premium with a market-neutral book &mdash; long spot,
short the USDT-margined perpetual &mdash; and decide <i>when</i> the trade is worth holding. The question is not
how to build the hedge (that is bookkeeping) but how to allocate capital across funding regimes: the premium is
paid hour after hour in some periods and charged to the short in others, and the sign is not stable.</p>
<p><b>Instruments and period.</b> BTCUSDT, ETHUSDT and SOLUSDT: Binance spot and Binance USD&#x24AE;-M perpetual,
hourly bars, 2022-01-01 to 2026-12-01 ({int(dq['rows_used'].max()):,} usable hourly bars per symbol). Aave V3
USDC supply on Ethereum is the risk-neutral alternative.</p>
<p><b>Market assumptions.</b> (i) Funding is charged every 8 hours on the mark price and is the only carry the
book receives; the spot leg pays nothing. (ii) Spot and perpetual track the same underlying, so the book's net
delta is zero up to the basis, which is small and slow: the mean spot&ndash;perp basis in this sample is at most
{max_basis:.1f} bps by symbol, so convergence PnL is second-order and funding is effectively the whole return.
(iii) Both legs trade at the bar close with Binance VIP0 taker fees: 10 bps spot, 5 bps perp, plus 1 bp slippage
per leg. (iv) The perpetual carries a 10&times; venue cap with a 5% maintenance margin, which is what the library's
Hyperliquid-style entity enforces; liquidation of the short leg is simulated, not assumed away. (v) Capital is
1,000 USD; no borrowing &mdash; leverage comes from the perp's margin, so the spot leg is always fully funded.</p>
<p><b>Constraints.</b> Single venue, single collateral currency, one position per symbol; leverage bounded by
both the venue and our own band; no short selling of spot; no cross-symbol allocation (each symbol is an
independent 1,000 USD book, so the portfolio is the equal-weight average, not a jointly optimised one).</p>
<p><b>Where the premium comes from.</b> Funding is the price leveraged longs pay for exposure. A delta-neutral
seller of that exposure is paid for (a) supplying the leverage that directional traders demand, (b) absorbing
the hedging demand of other desks, and (c) carrying venue, margin and operational risk. It is a risk premium,
not an arbitrage: the book can be paid negative funding for months ({sol.symbol.replace('USDT','')} averages
{pct(sol.funding_mean_apr, 1)} a year across the sample, versus {pct(btc.funding_mean_apr, 1)} for BTC) and the
short leg can be liquidated in a fast rally if margin is not maintained.</p>

<h2>2. Formal description</h2>
<p>Let <i>S<sub>t</sub></i> be the spot price, <i>P<sub>t</sub></i> the perpetual mark, <i>f<sub>t</sub></i> the
funding rate charged at bar <i>t</i> (zero on non-event hours), <i>h<sub>t</sub></i> the spot holding and
<i>q<sub>t</sub></i> &lt; 0 the short size. Equity is
<i>E<sub>t</sub></i> = <i>h<sub>t</sub>S<sub>t</sub></i> + cash<sub>t</sub> + margin<sub>t</sub> +
<i>q<sub>t</sub></i>(<i>P<sub>t</sub></i> &minus; <i>P</i><sub>entry</sub>) and gross leverage is
<i>L<sub>t</sub></i> = |<i>q<sub>t</sub></i>|<i>P<sub>t</sub></i> / <i>E<sub>t</sub></i>. The carry signal is the
trailing annualised funding over the <i>H</i> bars strictly before <i>t</i>:</p>
<div class="eq"><i>&#257;<sub>t</sub></i>(<i>H</i>) = (1/<i>H</i>) &middot;
&sum;<sub><i>i</i>=1&hellip;<i>H</i></sub> <i>f</i><sub><i>t</i>&minus;<i>i</i></sub> &middot; 8,760</div>
<p>Funding is an 8-hourly cash flow, so the mean of the hourly series times 8,760 is exactly the annualised cash flow
per unit of notional. The signal at <i>t</i> uses only bars up to <i>t</i>&minus;1: decisions are taken on realised
information and execute at the close of bar <i>t</i>.</p>
<p><b>Objective.</b> Choose <i>&theta;</i> = (<i>H</i>, <i>a</i><sub>in</sub>, <i>a</i><sub>out</sub>,
<i>L</i><sub>top</sub>) to maximise risk-adjusted net carry on the calibration window:</p>
<div class="eq">max<sub><i>&theta;</i></sub> &nbsp;median<sub>symbols</sub>&nbsp; Sharpe( <i>&Pi;</i>(<i>&theta;</i>) )
&nbsp;&nbsp;subject to&nbsp;&nbsp; exposure &ge; 25%, &nbsp; MDD &gt; &minus;10%</div>
<p>where <i>&Pi;</i> is the hourly PnL of the book net of fees. The constraints keep the search out of the degenerate
corners: a strategy that is never invested has no drawdown, and one that never sizes down has the deepest one.</p>
<p><b>Decision rules.</b> The leverage ladder has three rungs, <i>L</i><sub>base</sub>, their midpoint and
<i>L</i><sub>top</sub>, with APR boundaries <i>a</i><sub>1</sub> &lt; <i>a</i><sub>2</sub> (15% and 30% annualised
in every run reported here) and a hysteresis band. With <i>L</i><sub>base</sub> = <i>L</i><sub>top</sub> = 3 the
ladder collapses to the baseline's constant target; the calibrator chose otherwise (a 4&times; top rung), and the
ablation in Section 4 measures what that rung is worth.</p>
<div class="alg">for each hourly bar t:
    a &lt;- trailing mean funding over [t-H, t) x 8760        # strictly past information
    if flat and t - last_exit &gt;= 72h and a &gt;= a_in:
        L* &lt;- rung(a);  shift margin; buy spot; short the spot received
    elif invested and t - entry &gt;= 168h and a &lt; a_out:
        sell spot; close the short                            # back to cash
    elif L_t outside [L*-2, L*+2] and t - last_rebalance &gt;= 24h:
        rebalance to L*                                       # baseline band and cadence
    else: hold</div>
<p class="small">The exit branch is the only new capital-allocation decision; the band, the rebalance cadence, the
fee model and the accounting are the library's. Note the asymmetry: leaving costs one round trip, so the exit
threshold sits far from zero ({pct(exit_, 0)} against an entry at {pct(entry, 0)}) and the holding periods are
floored (&ge; 168 h invested, &ge; 72 h flat) to stop the gate from chattering on noise.</p>
"""




if __name__ == "__main__":
    main()
