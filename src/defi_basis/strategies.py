"""Strategy implementations, all built on the *fractal-defi* strategy engine.

Three arms share one engine, one entity wiring and one fee model, so that the
only difference between them is the **decision rule**:

``NaiveBasis``
    The library's ``BasisTradingStrategy`` verbatim (fixed target leverage,
    rebalance only when leverage leaves a static band).  This is the baseline
    the project starts from: fractal-defi 1.4.0, ``examples/basis``.

``StaticLeverageBasis``
    Enter once at the target leverage and never touch the book again.  The
    "fixed static leverage with no rebalancing" baseline required for basis
    strategies.

``FundingAwareBasis``
    The proposed strategy: a trailing funding signal gates entry/exit and
    scales the leverage band.  Everything else (accounting, funding accrual,
    liquidation, fees) is the library's own entity code, untouched.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from fractal.core.base import Action, ActionToTake, BaseStrategy
from fractal.core.entities import (
    HyperliquidEntity,
    UniswapV3SpotEntity,
    BasePerpEntity,
    BaseSpotEntity,
)
from fractal.core.base import NamedEntity
from fractal.strategies.basis_trading_strategy import (
    BasisTradingStrategy,
    BasisTradingStrategyHyperparams,
    _delegate_negative_spot_amount,
)

HOURS_PER_YEAR = 365 * 24


def _delegate_spot_cash(strategy: BaseStrategy) -> float:
    """Resolve ``SPOT`` free cash at execute time (after any transfer)."""
    return strategy.get_entity("SPOT").internal_state.cash


def _delegate_spot_amount(strategy: BaseStrategy) -> float:
    """Resolve the spot product held at execute time — the size of the short."""
    return strategy.get_entity("SPOT").internal_state.amount


@dataclass
class BasisParams(BasisTradingStrategyHyperparams):
    """Leverage-band parameters plus the venue costs used by every arm."""

    SPOT_FEE: float = 0.0010
    PERP_FEE: float = 0.0005
    VENUE_MAX_LEVERAGE: float = 10.0


@dataclass
class FundingAwareParams(BasisParams):
    """Extra knobs of the funding-aware overlay."""

    LOOKBACK_HOURS: int = 168
    ENTRY_APR: float = 0.01
    EXIT_APR: float = -0.03
    LEV_BASE: float = 3.0            # baseline parity: same target leverage as the library baseline
    LEV_TOP: float = 3.0             # target leverage in the richest carry tier (3.0 = no upsize)
    TIER_APR1: float = 0.15          # APR boundary base -> intermediate tier
    TIER_APR2: float = 0.30          # APR boundary intermediate -> top tier
    TIER_HYSTERESIS: float = 0.01    # APR overshoot needed to switch tier
    MIN_TIER_HOLD_H: int = 168       # at most one tier switch per week
    MIN_INVESTED_H: int = 168        # minimum holding period once the book is on
    MIN_FLAT_H: int = 72             # cooldown after an exit before a new entry
    BAND: float = 2.0
    REBALANCE_COOLDOWN_H: int = 24


class _BasisWiring:
    """Register the two legs with per-leg fees (the library example charges both legs equally)."""

    def set_up(self) -> None:
        self.register_entity(
            NamedEntity(
                entity_name="HEDGE",
                entity=HyperliquidEntity(
                    trading_fee=self._params.PERP_FEE,
                    max_leverage=self._params.VENUE_MAX_LEVERAGE,
                ),
            )
        )
        self.register_entity(
            NamedEntity(
                entity_name="SPOT",
                entity=UniswapV3SpotEntity(trading_fee=self._params.SPOT_FEE),
            )
        )
        super().set_up()


class NaiveBasis(_BasisWiring, BasisTradingStrategy):
    """Baseline: fixed-leverage basis with a static rebalance band (library default logic)."""

    PARAMS_CLS = BasisParams


class StaticLeverageBasis(_BasisWiring, BasisTradingStrategy):
    """Baseline: enter once at target leverage, never rebalance."""

    PARAMS_CLS = BasisParams

    _entered: bool = False

    def predict(self) -> list[ActionToTake]:
        if self._entered:
            return []
        self._entered = True
        self._debug("static leverage entry")
        return self._deposit_into_strategy()


class FundingAwareBasis(_BasisWiring, BasisTradingStrategy):
    """Proposed strategy: funding-gated entry/exit with carry-scaled leverage."""

    PARAMS_CLS = FundingAwareParams

    def set_up(self) -> None:
        super().set_up()
        self._rates: deque[float] = deque(maxlen=max(1, int(self._params.LOOKBACK_HOURS)))
        self._min_obs: int = min(int(self._params.LOOKBACK_HOURS), 24)
        self._bootstrapped: bool = False
        self._bar: int = 0
        self._last_rebalance_bar: int = -10 ** 9
        self._tier: int | None = None
        self._tier_bar: int = 0
        self._invested_bar: int = 0
        self._flat_bar: int = -10 ** 9
        self._signal_history: list[float] = []
        self._mode_history: list[str] = []

    # ------------------------------------------------------------------ signal
    @property
    def lookback_hours(self) -> int:
        return int(self._params.LOOKBACK_HOURS)

    def trailing_apr(self) -> float:
        """Annualised mean funding over the bars *before* the current one.

        The current bar's funding is deliberately excluded: decisions are taken
        with information available strictly before the bar they are executed on.
        """
        if len(self._rates) < self._min_obs:
            return float("nan")
        return float(sum(self._rates) / len(self._rates)) * HOURS_PER_YEAR

    def _record_rate(self, hedge: BasePerpEntity) -> None:
        self._rates.append(float(hedge.global_state.funding_rate))

    def _tier_thresholds(self) -> list[float]:
        """Ascending APR boundaries of the carry ladder (first is always 0)."""
        p = self._params
        lo, hi = sorted((float(p.TIER_APR1), float(p.TIER_APR2)))
        return [0.0, lo, hi]

    def _tier_ladder(self) -> list[float]:
        """Target leverage per tier: baseline parity first, venue-risk-capped top."""
        p = self._params
        base = max(1.0, float(p.LEV_BASE))
        top = max(base, float(p.LEV_TOP))
        return [base, 0.5 * (base + top), top]

    def _tier_decision(self, apr: float) -> int:
        """Pick the carry tier with hysteresis and a minimum holding period.

        Hysteresis matters for cost, not for elegance: without it a signal that
        hovers on a boundary re-targets the whole book every few hours, and each
        re-target pays fees on the full notional.
        """
        p = self._params
        thr = self._tier_thresholds()
        ladder = self._tier_ladder()
        known = sum(1 for t in thr if apr >= t) - 1
        candidate = max(0, min(len(ladder) - 1, known))

        if self._tier is None:
            self._tier, self._tier_bar = candidate, self._bar
            return self._tier
        if self._bar - self._tier_bar < int(p.MIN_TIER_HOLD_H):
            return self._tier

        if candidate > self._tier:
            if apr >= thr[candidate] + p.TIER_HYSTERESIS:
                self._tier, self._tier_bar = candidate, self._bar
        elif candidate < self._tier:
            if apr < thr[self._tier] - p.TIER_HYSTERESIS:
                self._tier, self._tier_bar = candidate, self._bar
        return self._tier

    def target_leverage(self, apr: float) -> float:
        """Target leverage for the current carry tier.

        The bottom tier equals the baseline's fixed leverage, so in an ordinary
        funding regime the overlay *is* the baseline; the overlay only acts when
        carry is rich (scale up) or negative (exit).
        """
        ladder = self._tier_ladder()
        if apr != apr:  # NaN: no history yet
            return float(max(1.0, self._params.LEV_BASE))
        return float(ladder[self._tier_decision(apr)])

    def _apply_band(self, target: float) -> None:
        """Point the inherited leverage-band logic at the current target."""
        self._params.TARGET_LEVERAGE = target
        self._params.MIN_LEVERAGE = max(1.0, target - self._params.BAND)
        self._params.MAX_LEVERAGE = target + self._params.BAND

    @staticmethod
    def _is_flat(hedge: BasePerpEntity, spot: BaseSpotEntity) -> bool:
        return abs(hedge.size) < 1e-12 and abs(spot.internal_state.amount) < 1e-12

    # ----------------------------------------------------------------- actions
    def _bootstrap(self) -> list[ActionToTake]:
        """Park the initial capital in the spot account as cash (earns nothing)."""
        self._bootstrapped = True
        return [
            ActionToTake(
                entity_name="SPOT",
                action=Action("deposit", {"amount_in_notional": self._params.INITIAL_BALANCE}),
            )
        ]

    def _enter(self, hedge: BasePerpEntity, spot: BaseSpotEntity, target: float) -> list[ActionToTake]:
        """Scale a flat book up to ``target`` leverage, reusing cash already held."""
        p = self._params
        equity = hedge.balance + spot.balance
        if equity <= 0:  # wiped out: nothing to invest
            return []

        target_hedge = equity / (1.0 + target)
        target_spot = equity - target_hedge
        move = target_hedge - hedge.balance

        actions: list[ActionToTake] = []
        if move > 0:  # shift spot cash into the perp margin account
            actions += [
                ActionToTake("HEDGE", Action("deposit", {"amount_in_notional": move})),
                ActionToTake("SPOT", Action("withdraw", {"amount_in_notional": move})),
            ]
        elif move < 0:  # release excess margin back to the spot account
            actions += [
                ActionToTake("HEDGE", Action("withdraw", {"amount_in_notional": -move})),
                ActionToTake("SPOT", Action("deposit", {"amount_in_notional": -move})),
            ]
        # buy exactly the spot cash available, then short the product actually received
        actions += [
            ActionToTake("SPOT", Action("buy", {"amount_in_notional": _delegate_spot_cash})),
            ActionToTake("HEDGE", Action("open_position", {"amount_in_product": _delegate_negative_spot_amount})),
        ]
        self._debug(f"enter at target leverage {target:.2f}, spot notional {target_spot:.2f}")
        return actions

    def _exit(self) -> list[ActionToTake]:
        """Unwind both legs into cash (delta-neutral by construction)."""
        self._debug("exit: funding carry below the exit threshold")
        return [
            ActionToTake("SPOT", Action("sell", {"amount_in_product": _delegate_spot_amount})),
            ActionToTake("HEDGE", Action("close_position", {})),
        ]

    # ------------------------------------------------------------------ policy
    def predict(self) -> list[ActionToTake]:
        self._bar += 1
        hedge: BasePerpEntity = self.get_entity("HEDGE")
        spot: BaseSpotEntity = self.get_entity("SPOT")
        apr = self.trailing_apr()
        self._record_rate(hedge)
        self._signal_history.append(apr)

        if not self._bootstrapped:
            self._mode_history.append("bootstrap")
            return self._bootstrap()

        if self._is_flat(hedge, spot):
            ready = self._bar - self._flat_bar >= int(self._params.MIN_FLAT_H)
            if ready and apr == apr and apr >= self._params.ENTRY_APR:
                target = self.target_leverage(apr)
                self._apply_band(target)
                self._mode_history.append("enter")
                self._last_rebalance_bar = self._bar
                self._invested_bar = self._bar
                return self._enter(hedge, spot, target)
            self._mode_history.append("flat")
            return []

        held = self._bar - self._invested_bar
        if apr == apr and apr < self._params.EXIT_APR and held >= int(self._params.MIN_INVESTED_H):
            self._mode_history.append("exit")
            self._last_rebalance_bar = self._bar
            self._flat_bar = self._bar
            return self._exit()

        self._apply_band(self.target_leverage(apr))
        actions = super().predict()
        if actions:
            # A voluntary rebalance (band breach) is postponed inside the cooldown;
            # a hedge that ran out of margin is always repaired immediately, because
            # that is the library's liquidation-recovery path, not a fee-driven one.
            in_cooldown = self._bar - self._last_rebalance_bar < self._params.REBALANCE_COOLDOWN_H
            if in_cooldown and hedge.balance > 0:
                self._mode_history.append("hold(no_rebalance)")
                return []
            self._last_rebalance_bar = self._bar
            self._mode_history.append("rebalance")
            return actions
        self._mode_history.append("hold")
        return []


def funding_apr_series(frame) -> "object":
    """Annualised funding APR from an hourly funding column (helper for plots/analysis)."""
    return frame["funding_rate"] * HOURS_PER_YEAR
