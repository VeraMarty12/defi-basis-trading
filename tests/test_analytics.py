"""Fast, network-free checks of the analysis layer.

    python -m unittest discover -s tests -v

These cover the pieces where a silent bug would be invisible in the paper:
the metric definitions, the PnL attribution identity, the liquidation counter,
the pandas-3 ``to_dataframe`` contract, and the config round trip.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from defi_basis import analytics as A  # noqa: E402
from defi_basis.backtest import EquityCurveResult, lending_result  # noqa: E402
from defi_basis.config import load_config  # noqa: E402
from defi_basis.strategies import FundingAwareParams  # noqa: E402

WINDOW = (pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-04-01", tz="UTC"))


def _hourly_index(hours: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")


class TestConfig(unittest.TestCase):
    def test_dates_are_timezone_aware(self):
        cfg = load_config(ROOT / "config" / "base.yaml")
        for value in (cfg.data.start, cfg.data.stress_end, cfg.data.in_sample_end, cfg.data.end):
            self.assertIsNotNone(value.tzinfo)
        self.assertLess(cfg.data.start, cfg.data.stress_end)
        self.assertLess(cfg.data.stress_end, cfg.data.in_sample_end)
        self.assertLess(cfg.data.in_sample_end, cfg.data.end)

    def test_round_trip_serialises_dates(self):
        cfg = load_config(ROOT / "config" / "base.yaml")
        payload = cfg.to_dict()
        self.assertIsInstance(payload["data"]["start"], str)
        self.assertEqual(tuple(payload["data"]["symbols"]), cfg.data.symbols)


class TestMetrics(unittest.TestCase):
    def test_max_drawdown_known_series(self):
        equity = pd.Series([100.0, 120.0, 90.0, 110.0])
        self.assertAlmostEqual(A.max_drawdown(equity), -0.25)

    def test_flat_curve_has_no_drawdown_and_zero_sharpe(self):
        equity = pd.Series(1_000.0, index=_hourly_index(720))
        result = EquityCurveResult(equity=equity)
        metrics = A.compute_metrics(result, WINDOW, 1_000.0)
        self.assertAlmostEqual(metrics.net_pnl, 0.0)
        self.assertAlmostEqual(metrics.max_drawdown, 0.0)
        self.assertEqual(metrics.sharpe, 0.0)
        self.assertEqual(metrics.n_trades, 0)

    def test_annualised_return_of_known_growth(self):
        hours = 365 * 24
        index = _hourly_index(hours)
        equity = pd.Series(1_000.0 * 1.1 ** np.linspace(0.0, 1.0, hours), index=index)
        metrics = A.compute_metrics(EquityCurveResult(equity=equity), (index[0], index[-1]), 1_000.0)
        # 10% over one year; the 1-bar edge effect of the len()/HOURS_PER_YEAR convention is ~1e-4
        self.assertAlmostEqual(metrics.annualised_return, 0.10, places=3)

    def test_attribution_identity(self):
        """net_pnl = funding - fees + basis_pnl by construction of compute_metrics."""
        equity = pd.Series(1_000.0 * (1.0 + 0.00001) ** np.arange(720), index=_hourly_index(720))
        metrics = A.compute_metrics(EquityCurveResult(equity=equity), WINDOW, 1_000.0)
        self.assertAlmostEqual(
            metrics.net_pnl, metrics.funding_income - metrics.fees_paid + metrics.basis_pnl, places=9
        )

    def test_liquidation_counter(self):
        index = _hourly_index(4)
        frame = pd.DataFrame(
            {
                "HEDGE_balance": [100.0, 90.0, 0.0, 0.0],
                "HEDGE_positions_0_amount": [-1.0, -1.0, -1.0, 0.0],
            },
            index=index,
        )
        self.assertEqual(A._hedge_liquidations(frame), 1)
        frame["HEDGE_balance"] = [100.0, 90.0, 80.0, 70.0]
        self.assertEqual(A._hedge_liquidations(frame), 0)


class TestResultContract(unittest.TestCase):
    def test_to_dataframe_exposes_timestamp_column(self):
        """pandas 3 no longer resolves set_index('timestamp') against the index name."""
        equity = pd.Series([1_000.0, 1_001.0, 1_002.0], index=_hourly_index(3))
        frame = EquityCurveResult(equity=equity).to_dataframe()
        self.assertIn("timestamp", frame.columns)
        self.assertEqual(len(frame.set_index("timestamp")), 3)

    def test_lending_result_compounds(self):
        index = _hourly_index(365 * 24 + 1)
        apy = pd.Series(0.05, index=index)
        result = lending_result(apy, (index[0], index[-1]), 1_000.0)
        self.assertAlmostEqual(result.equity.iloc[-1], 1_050.0, places=1)


class TestStrategyParams(unittest.TestCase):
    def test_params_default_to_baseline_parity(self):
        params = FundingAwareParams(MIN_LEVERAGE=1.0, TARGET_LEVERAGE=3.0, MAX_LEVERAGE=5.0, INITIAL_BALANCE=1_000.0)
        self.assertEqual(params.LEV_BASE, params.LEV_TOP)  # no leverage upsize unless calibrated
        self.assertLess(params.EXIT_APR, params.ENTRY_APR)
        self.assertGreaterEqual(params.MIN_INVESTED_H, 24)


if __name__ == "__main__":
    unittest.main()
