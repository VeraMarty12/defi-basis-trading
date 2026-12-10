"""Figures for the whitepaper, built only from the CSVs in ``results/metrics``.

Every plot is a pure function of the saved artefacts, so figures can be
regenerated without re-running a single backtest:

    python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

COLORS = {
    "naive": "#1f4e79",
    "static": "#8c8c8c",
    "funding_aware": "#c0392b",
    "lending": "#2e7d32",
}
LABELS = {
    "naive": "Naive basis (baseline)",
    "static": "Static leverage, no rebalancing",
    "funding_aware": "Funding-aware carry (proposed)",
    "lending": "Aave V3 USDC (risk-neutral)",
}
SHORT = {
    "naive": "Naive",
    "static": "Static",
    "funding_aware": "Funding-aware",
    "lending": "Aave USDC",
}

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
})


def _pct(decimals: int = 0):
    return FuncFormatter(lambda v, _: f"{v * 100:.{decimals}f}%")


def _date_axis(ax) -> None:
    """Compact, non-overlapping date ticks (matplotlib's default collides here)."""
    locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_horizontalalignment("center")


#: Arms drawn on the equity figures.  The static-leverage arm is deliberately absent: once it
#: liquidates it keeps only the naked spot leg, so its curve is off-scale and belongs in a table.
EQUITY_ARMS = ("naive", "lending", "funding_aware")


def load_equity(metrics_dir: Path, symbol: str) -> pd.DataFrame:
    frame = pd.read_csv(metrics_dir / f"equity_{symbol}.csv", index_col=0, parse_dates=True)
    return frame


# --------------------------------------------------------------------- figure 1
def plot_equity(metrics_dir: Path, out: Path, symbols: list[str], window: str = "out_of_sample") -> Path:
    """Equity curves of the plot arms on one window, plus their drawdowns."""
    fig, axes = plt.subplots(2, len(symbols), figsize=(7.2, 3.2), sharex="col",
                             gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.12})
    if len(symbols) == 1:
        axes = axes.reshape(2, 1)

    handles: list = []
    seen: set[str] = set()
    for col, symbol in enumerate(symbols):
        frame = load_equity(metrics_dir, symbol)
        top, bottom = axes[0, col], axes[1, col]
        for arm in EQUITY_ARMS:
            column = f"{arm}__{window}"
            if column not in frame.columns:
                continue
            series = frame[column].dropna()
            if series.empty:
                continue
            line, = top.plot(series.index, series.values, color=COLORS[arm], label=LABELS[arm],
                             linestyle="--" if arm == "lending" else "-",
                             linewidth=1.3 if arm == "funding_aware" else 1.0)
            if arm not in seen:
                handles.append(line)
                seen.add(arm)
            drawdown = series / series.cummax() - 1.0
            bottom.plot(drawdown.index, drawdown.values, color=COLORS[arm], linewidth=0.8)
        top.set_title(symbol.replace("USDT", "/USDT"))
        top.axhline(1000.0, color="black", linewidth=0.5, alpha=0.5)
        top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        bottom.yaxis.set_major_formatter(_pct())
        floor = float(bottom.get_ylim()[0])
        bottom.set_ylim(min(floor, -0.02) * 1.05, 0.004)
        if col == 0:
            top.set_ylabel("Equity, USD (start 1,000)")
            bottom.set_ylabel("Drawdown")
        _date_axis(bottom)
    fig.align_ylabels()
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------- figure 2
def plot_signal_and_leverage(metrics_dir: Path, out: Path, symbol: str = "BTCUSDT",
                             entry_apr: float = 0.01, exit_apr: float = -0.03) -> Path:
    """Realised funding APR by calendar month + the leverage path of both books."""
    frame = load_equity(metrics_dir, symbol)
    oos = "out_of_sample"
    improved = frame[f"funding_aware__{oos}"].dropna()
    naive = frame[f"naive__{oos}"].dropna()

    funding = pd.read_csv(metrics_dir / "funding_apr_monthly.csv", index_col=0, parse_dates=True)
    monthly = funding[symbol]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    ax.bar(monthly.index, monthly.values, width=20, color="#4c72b0", alpha=0.85)
    right = monthly.index[-1]
    ax.axhline(entry_apr, color="#c0392b", linewidth=0.9, linestyle="--")
    ax.annotate(f"entry gate {entry_apr:+.0%}", xy=(right, entry_apr), xytext=(-2, 3),
                textcoords="offset points", color="#c0392b", ha="right", va="bottom", fontsize=6)
    ax.axhline(exit_apr, color="#c0392b", linewidth=0.9, linestyle=":")
    ax.annotate(f"exit gate {exit_apr:+.0%}", xy=(right, exit_apr), xytext=(-2, -3),
                textcoords="offset points", color="#c0392b", ha="right", va="top", fontsize=6)
    ax.axhline(0.0, color="black", linewidth=0.5)
    ax.yaxis.set_major_formatter(_pct(0))
    ax.set_title(f"{symbol.replace('USDT', '')}: realised funding, monthly mean")
    ax.set_ylabel("Annualised funding APR")
    _date_axis(ax)

    ax = axes[1]
    lev_improved = _leverage_from_equity(metrics_dir, symbol, "funding_aware", oos)
    lev_naive = _leverage_from_equity(metrics_dir, symbol, "naive", oos)
    # the first bar has no position yet; starting there would draw a useless spike to zero
    starts = [s[s > 0].index.min() for s in (lev_naive, lev_improved) if (s > 0).any()]
    start = max(starts) if starts else lev_naive.index[0]
    ax.plot(lev_naive.loc[start:].index, lev_naive.loc[start:].values, color=COLORS["naive"], label="Naive")
    ax.plot(lev_improved.loc[start:].index, lev_improved.loc[start:].values,
            color=COLORS["funding_aware"], label="Funding-aware")
    ax.set_title("Gross leverage, out-of-sample")
    ax.set_ylabel("Perp notional / equity")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_ylim(bottom=0.0)
    _date_axis(ax)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _leverage_from_equity(metrics_dir: Path, symbol: str, arm: str, window: str) -> pd.Series:
    """Perp-notional-over-equity series saved by ``run_backtest.py``."""
    frame = pd.read_csv(metrics_dir / f"leverage_{symbol}.csv", index_col=0, parse_dates=True)
    return frame[f"{arm}__{window}"].dropna()


# --------------------------------------------------------------------- figure 3
def plot_calibration(metrics_dir: Path, out: Path, selected: dict | None = None) -> Path:
    """In-sample median Sharpe across the (entry APR x exit APR) grid."""
    table = pd.read_csv(metrics_dir / "calibration.csv")
    table = table[table.lev_top == table.lev_top.iloc[0]] if "lev_top" in table else table
    pivot = table.pivot_table(index="entry_apr", columns="exit_apr", values="sharpe", aggfunc="median")

    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto", origin="lower",
                   vmin=np.nanmin(pivot.values), vmax=max(0.05, np.nanmax(pivot.values)))
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:.0%}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{i:.0%}" for i in pivot.index])
    ax.set_xlabel("EXIT_APR gate (negative carry tolerated)")
    ax.set_ylabel("ENTRY_APR gate")
    ax.grid(False)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.values[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6, zorder=3)
    if selected:
        rows, cols = list(pivot.index), list(pivot.columns)
        entry = min(rows, key=lambda r: abs(r - selected["entry_apr"]))
        exit_ = min(cols, key=lambda c: abs(c - selected["exit_apr"]))
        ax.scatter([cols.index(exit_)], [rows.index(entry)], marker="s", s=430,
                   facecolors="none", edgecolors="black", linewidths=1.4, zorder=2)
    ax.set_title("Calibration: median Sharpe across symbols (in-sample)")
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------- figure 4
def plot_attribution(metrics_dir: Path, out: Path, symbols: list[str], window: str = "out_of_sample") -> Path:
    """Funding income vs. fees vs. residual basis PnL, per symbol and arm."""
    rows = []
    for symbol in symbols:
        metrics = pd.read_csv(metrics_dir / "metrics_all.csv")
        subset = metrics[(metrics.symbol == symbol) & (metrics.window == window)]
        for _, row in subset.iterrows():
            if row["strategy"] == "lending":
                continue
            rows.append({
                "symbol": symbol,
                "strategy": row["strategy"],
                "funding": row["funding_income"],
                "fees": -row["fees_paid"],
                "basis": row["basis_pnl"],
                "net": row["net_pnl"],
            })
    data = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    symbols_in = list(dict.fromkeys(data.symbol))
    # the static arm's residual basis leg (-501 / -652 USD) would flatten every other bar;
    # it is reported in the results table instead
    arms = ["naive", "funding_aware"]
    width = 0.30
    xs = np.arange(len(symbols_in))
    for k, arm in enumerate(arms):
        offset = (k - (len(arms) - 1) / 2) * width
        subset = data[data.strategy == arm].set_index("symbol").reindex(symbols_in)
        bottom_pos = np.zeros(len(symbols_in))
        bottom_neg = np.zeros(len(symbols_in))
        for component, color, hatch in (
            ("funding", "#2e7d32", None),
            ("fees", "#b71c1c", "//"),
            ("basis", "#4c72b0", None),
        ):
            values = subset[component].fillna(0.0).to_numpy()
            bottom = np.where(values >= 0, bottom_pos, bottom_neg)
            ax.bar(xs + offset, values, width, bottom=bottom, color=color,
                   hatch=hatch, edgecolor="white", linewidth=0.2,
                   alpha=0.9 if arm == "funding_aware" else 0.55,
                   label=component if k == 0 else None)
            bottom_pos = bottom_pos + np.where(values >= 0, values, 0)
            bottom_neg = bottom_neg + np.where(values < 0, values, 0)
        ax.scatter(xs + offset, subset["net"].to_numpy(), marker="_", s=60, color="black", zorder=5,
                   label="net PnL" if k == 0 else None)
    ax.set_xticks(xs)
    ax.set_xticklabels([s.replace("USDT", "/USDT") for s in symbols_in])
    ax.axhline(0.0, color="black", linewidth=0.5)
    ax.set_ylabel("USD on 1,000 capital")
    ax.set_title("Out-of-sample PnL attribution (light = naive, saturated = funding-aware)")
    ax.legend(frameon=False, ncol=4, loc="lower left", fontsize=6)
    ax.margins(y=0.25)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------- figure 5
def plot_metrics_bars(metrics_dir: Path, out: Path, window: str = "out_of_sample") -> Path:
    """Sharpe and annualised return per symbol and arm (compact summary)."""
    metrics = pd.read_csv(metrics_dir / "metrics_all.csv")
    metrics = metrics[metrics.window == window]
    arms = ["lending", "naive", "static", "funding_aware"]
    symbols = list(dict.fromkeys(metrics.symbol))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.8))
    for ax, metric, title, fmt in (
        (axes[0], "annualised_return", "Annualised return", _pct(0)),
        (axes[1], "sharpe", "Sharpe ratio (cash-like lending omitted: vol ~ 0)", FuncFormatter(lambda v, _: f"{v:.1f}")),
    ):
        width = 0.2
        xs = np.arange(len(symbols))
        arm_list = arms if metric != "sharpe" else [a for a in arms if a != "lending"]
        for k, arm in enumerate(arm_list):
            subset = metrics[metrics.strategy == arm].set_index("symbol").reindex(symbols)
            ax.bar(xs + (k - (len(arm_list) - 1) / 2) * width, subset[metric].to_numpy(), width,
                   color=COLORS[arm], label=SHORT[arm],
                   alpha=1.0 if arm == "funding_aware" else 0.75)
        ax.set_xticks(xs)
        ax.set_xticklabels([s.replace("USDT", "") for s in symbols])
        ax.set_title(title)
        ax.yaxis.set_major_formatter(fmt)
        ax.axhline(0.0, color="black", linewidth=0.5)
        ax.legend(frameon=False, ncol=2, loc="upper right" if metric == "sharpe" else "lower left", fontsize=6)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def funding_monthly(frame: pd.DataFrame) -> pd.Series:
    """Mean annualised funding APR per calendar month from an hourly funding panel."""
    return frame["funding_rate"].resample("MS").mean() * 365 * 24
