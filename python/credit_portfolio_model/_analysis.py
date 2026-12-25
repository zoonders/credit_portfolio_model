"""Calculations behind the views of the dashboard."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import Portfolio, Simulation

Z95 = 1.959964
"""Quantile of the normal distribution for 95% confidence intervals"""
SECTIONS = 20
"""Parts of the trials used to estimate the error of a difference"""
MIN_SECTION_TAIL = 5
"""Least trials beyond the value at risk per section"""


@dataclass(frozen=True, kw_only=True, slots=True)
class Measures:
    """Risk measures at one level, with their uncertainty due to the limited number of trials"""

    level: float
    value_at_risk: float
    value_at_risk_interval: tuple[float | None, float | None]
    """95% confidence interval, `None` if there are too few trials to give a limit"""
    expected_shortfall: float
    expected_shortfall_error: float

    def to_json(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "var": self.value_at_risk,
            "var_interval": self.value_at_risk_interval,
            "es": self.expected_shortfall,
            "es_error": self.expected_shortfall_error,
        }


def measures(sim: Simulation, levels: Iterable[float]) -> list[Measures]:
    """Risk measures at several levels"""
    levels, n = sorted(levels), sim.num_trials
    # Only the trials beyond the lowest level matter
    tail = sim.losses >= sim.value_at_risk(levels[0])
    losses = sim.losses[tail]
    weights = np.ones(len(losses)) if sim.weights is None else sim.weights[tail]

    def error(x: NDArray[np.float64]) -> float:
        """Standard error of the mean over all trials, `x` is 0 in those not in the tail"""
        return math.sqrt(max(float(x @ x) / n - (float(x.sum()) / n) ** 2, 0.0) / n)

    out = []
    for q in levels:
        var = sim.value_at_risk(q)
        # Error of the simulated probability to exceed the VaR, as a shift of its level
        shift = Z95 * error(weights * (losses >= var))
        low, high = q - shift, q + shift
        out.append(
            Measures(
                level=q,
                value_at_risk=var,
                value_at_risk_interval=(
                    sim.value_at_risk(low) if low > 0 else None,
                    # Needs at least one trial beyond the limit
                    sim.value_at_risk(high) if (1 - high) * n >= 1 else None,
                ),
                expected_shortfall=sim.expected_shortfall(q),
                expected_shortfall_error=error(weights * np.maximum(losses - var, 0)) / (1 - q),
            )
        )
    return out


@dataclass(frozen=True, kw_only=True, slots=True)
class Scenario:
    """Changes of a portfolio on the page"""

    clients: Mapping[str, float] = field(default_factory=dict)
    """Factor on the size by client id, 0 removes the client"""
    factor: int | None = None
    """Risk factor to shock, `None` for all of them"""
    shock: float = 0.0
    """Shift of the mean of the factor in standard deviations, positive values are adverse"""
    correlated: bool = True
    """The other factors move as expected from their correlation with the shocked one"""
    downgrade: int = 0
    """Rating classes all clients get worse"""

    def __post_init__(self) -> None:
        def number(x: object) -> bool:
            return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)

        def whole(x: object) -> bool:
            return isinstance(x, int) and not isinstance(x, bool)

        if not isinstance(self.clients, Mapping):
            raise ValueError("clients must map client ids to factors")
        for client, scale in self.clients.items():
            if not number(scale) or not 0 <= scale <= 100:
                raise ValueError(f"client {client}: the new size must be between 0% and 10,000%")
        if self.factor is not None and (not whole(self.factor) or self.factor < 0):
            raise ValueError("factor must be the number of a risk factor")
        if not number(self.shock) or abs(self.shock) > 10:
            raise ValueError("shock must be between -10 and 10 standard deviations")
        if not isinstance(self.correlated, bool):
            raise ValueError("correlated must be true or false")
        if not whole(self.downgrade) or not 0 <= self.downgrade <= 100:
            raise ValueError("downgrade must be a whole number of rating classes, not negative")
        if not self.shock and not self.downgrade and all(s == 1 for s in self.clients.values()):
            raise ValueError("the scenario changes nothing")

    def factor_shift(self, correlation: NDArray[np.float64]) -> NDArray[np.float64]:
        """Shift of the mean of every risk factor"""
        std_dev = np.sqrt(np.diag(correlation))
        if self.factor is None:
            return self.shock * std_dev
        if self.factor >= len(correlation):
            raise ValueError(f"there is no risk factor {self.factor}")
        if self.correlated:
            return self.shock * correlation[:, self.factor] / std_dev[self.factor]
        return np.where(np.arange(len(correlation)) == self.factor, self.shock * std_dev, 0.0)

    def apply(self, pf: Portfolio) -> Portfolio:
        shift = self.factor_shift(pf.correlation) if self.shock else None
        return pf.scenario(scale=self.clients, factor_shift=shift, downgrade=self.downgrade)


def _tail(losses: NDArray[np.float64], weights: NDArray[np.float64] | None, level: float, start: float) -> tuple[float, float]:
    """Value at risk and expected shortfall. Tries it with the losses from `start` on first"""
    n = len(losses)
    for low in (start, -math.inf):
        part = losses >= low
        x = losses[part]
        order = np.argsort(-x)
        x = x[order]
        w = np.ones(len(x)) if weights is None else weights[part][order]
        beyond = np.flatnonzero(np.cumsum(w) > (1 - level) * n * (1 + 1e-12))
        if len(beyond):
            break
    var = float(x[beyond[0]] if len(beyond) else x[-1])
    return var, var + float(w @ np.maximum(x - var, 0)) / (n * (1 - level))


def change_errors(before: Simulation, after: Simulation, level: float) -> dict[str, float | None]:
    """Standard errors of the changes of the risk measures between two simulations with the same
    random numbers. `None` if there are too few trials.

    The changes are computed separately for `SECTIONS` parts of the trials. Their spread shows how
    much the change over all trials is due to chance.
    """
    size = before.num_trials // SECTIONS
    changes: dict[str, list[float]] = {"std_dev": [], "var": [], "es": []}
    if size * (1 - level) < MIN_SECTION_TAIL * (1 - 1e-9):
        return dict.fromkeys(changes, None)
    wide = 1 - 4 * (1 - level)
    start = [sim.value_at_risk(wide) if wide > 0 else -math.inf for sim in (before, after)]
    for k in range(SECTIONS):
        part = slice(k * size, (k + 1) * size)
        results = []
        for sim, low in zip((before, after), start):
            losses, weights = sim.losses[part], None if sim.weights is None else sim.weights[part]
            w = 1.0 if weights is None else weights
            mean = float(np.mean(w * losses))
            results.append((math.sqrt(float(np.mean(w * (losses - mean) ** 2))), *_tail(losses, weights, level, low)))
        for values, old, new in zip(changes.values(), *results):
            values.append(new - old)
    return {name: float(np.std(x, ddof=1)) / math.sqrt(SECTIONS) for name, x in changes.items()}
