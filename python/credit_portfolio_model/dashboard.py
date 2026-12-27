"""Live dashboard of a simulation in the browser: loss distribution, where the risk comes from, scenarios.

    python -m credit_portfolio_model.dashboard ../data/sample

The simulation runs in batches of growing size, so that the updates of the page do not slow it down
when there are many trials. After every batch the page shows the loss
distribution, the risk measures and the clients with the largest risk contributions of all trials
so far, so it is visible how the results settle with the number of trials. The trials are the same
as those of `Portfolio.simulate` with the same seed and chunk size, whatever the batches are.

The server only uses the standard library and listens on this computer only by default.
"""

import argparse
import csv
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import webbrowser
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from os import PathLike
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
from numpy.typing import NDArray

from . import MeanShift, Portfolio, Simulation
from ._analysis import Measures, Scenario, change_errors, measures

__all__ = ["CHUNK_SIZE", "CSV_FILES", "Scenario", "Session", "Settings", "Snapshot", "main", "make_server", "serve"]

CSV_FILES = (
    "correlation_matrix.csv",
    "borrower.csv",
    "risk_factors.csv",
    "transition_probabilities.csv",
    "exposures.csv",
    "valuations.csv",
)
"""Files of a portfolio, see `Portfolio.from_csv`"""

CHUNK_SIZE = 1_000
"""Trials per chunk. Smaller than the default of `Portfolio.simulate`, for an early first result"""

MAX_TRIALS = 20_000_000
MAX_SNAPSHOTS = 300
MAX_UPLOAD = 1 << 30
TOP_CLIENTS = 15
RANKS = ("contribution", "incremental", "expected_loss", "value")
MAX_FOUND = 200
"""Most clients listed by a search"""
BINS = 60
BATCH_SECONDS = 0.4
"""Longest time to simulate between two updates, as long as the updates are fast"""
GROWTH = 0.1
"""Size of a batch relative to the trials so far, as long as the updates are fast"""
UPDATE_RATIO = 4
"""An update takes longer the more trials there are, as it sorts all of them. The batches grow so that
the simulation takes at least this many times as long as the updates"""
MAX_GROWTH = 0.25
"""Limit of the size of these larger batches relative to the trials so far"""
DETAILS_GROWTH = 4
"""The incremental value at risk and the losses beyond the value at risk are updated when the trials grew by this factor, and at the end"""
LEVELS = (0.95, 0.99, 0.995, 0.999, 0.9997)
"""Levels of the risk measures table, besides the one of the settings"""
TAIL_PARTS = 100
"""Bars in the chart of the losses beyond the value at risk. With more trials, a bar is the average of several"""
MAX_GROUPS = 50
"""Most risk groups listed"""
MAX_RELATED = 10
"""Clients with the highest correlation listed per client"""
MAX_MEMBERS = 50
"""Most other clients of its risk group listed per client"""
MAX_CORRELATED_GROUPS = 200
"""Risk groups with the highest correlation listed per risk group"""
MAX_POINTS = 3_000
"""Most clients in the chart of risk against size"""


@dataclass(frozen=True, kw_only=True, slots=True)
class Settings:
    """Settings of a simulation run"""

    trials: int = 1_000_000
    level: float = 0.999
    seed: int = 0
    importance_sampling: bool = False

    def __post_init__(self) -> None:
        for name, value in (("trials", self.trials), ("seed", self.seed)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be a whole number")
        if not isinstance(self.level, float) or not 0.5 <= self.level <= 0.9999:
            raise ValueError("level must be between 0.5 and 0.9999")
        if not 1 <= self.trials <= MAX_TRIALS:
            raise ValueError(f"trials must be between 1 and {MAX_TRIALS:,}")
        if not 0 <= self.seed < 2**64:
            raise ValueError("seed must be between 0 and 2^64 - 1")
        # Only simulations of full chunks can be continued
        object.__setattr__(self, "trials", math.ceil(self.trials / CHUNK_SIZE) * CHUNK_SIZE)


@dataclass(frozen=True, kw_only=True, slots=True, eq=False)
class Tail:
    """Mean losses in all trials beyond the value at risk, sorted by the loss of the portfolio
    (descending) and split into parts of the same number of trials"""

    trials: int
    """Number of trials beyond the value at risk"""
    portfolio: NDArray[np.float64]
    """Mean loss of the portfolio per part"""
    clients: NDArray[np.float64]
    """Mean loss of the borrowers (rows) per part (columns)"""


@dataclass(frozen=True, kw_only=True, slots=True, eq=False)
class Details:
    """Results that need to simulate trials again"""

    trials: int
    """Number of trials they are based on"""
    incremental: NDArray[np.float64]
    """Incremental value at risk per borrower"""
    incremental_error: NDArray[np.float64]
    """Its standard error, `nan` if there are too few trials"""
    factor_mean: NDArray[np.float64]
    """Mean of every risk factor in the tail"""
    factors: NDArray[np.float64]
    """Contributions of the risk factors (columns) to the expected shortfall per borrower (rows)"""
    baseline: NDArray[np.float64]
    """Expected loss with average risk factors per borrower"""
    group: NDArray[np.float64]
    """Contribution of its risk group to the expected shortfall per borrower"""
    migrations: NDArray[np.float64]
    """Probabilities of the rating classes (columns) in the tail per borrower (rows)"""
    tail: Tail | None
    """Losses beyond the value at risk. At the end of the simulation they come with the final contributions"""


@dataclass(frozen=True, kw_only=True, slots=True, eq=False)
class Snapshot:
    """Results after a number of trials. The standard errors and intervals are the uncertainty
    due to the limited number of trials."""

    trials: int
    seconds: float
    mean: float
    mean_error: float
    std_dev: float
    value_at_risk: float
    value_at_risk_interval: tuple[float | None, float | None]
    """95% confidence interval, `None` if there are too few trials to give a limit"""
    expected_shortfall: float
    expected_shortfall_error: float
    contributions: NDArray[np.float64]
    """Contributions to the expected shortfall per borrower"""
    measures: Sequence[Measures] = ()
    """Risk measures at all levels of the table that the trials are enough for"""
    details: "Details | None" = None
    """Not updated in every snapshot"""
    final: bool = False
    """The contributions use the final value at risk for all trials, not the one at the time"""

    @classmethod
    def of(cls, sim: Simulation, level: float, seconds: float, contributions: NDArray[np.float64]) -> "Snapshot":
        losses, n = sim.losses, sim.num_trials
        weights = 1.0 if sim.weights is None else sim.weights
        known = measures(sim, {level} | {q for q in LEVELS if (1 - q) * n >= 1})
        own = next(m for m in known if m.level == level)
        return cls(
            trials=n,
            seconds=seconds,
            mean=sim.mean,
            mean_error=float(np.std(weights * losses)) / math.sqrt(n),
            std_dev=sim.std_dev,
            value_at_risk=own.value_at_risk,
            value_at_risk_interval=own.value_at_risk_interval,
            expected_shortfall=own.expected_shortfall,
            expected_shortfall_error=own.expected_shortfall_error,
            contributions=contributions,
            measures=known,
        )

    def statistics(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "seconds": self.seconds,
            "mean": self.mean,
            "mean_error": self.mean_error,
            "std_dev": self.std_dev,
            "var": self.value_at_risk,
            "var_interval": self.value_at_risk_interval,
            "es": self.expected_shortfall,
            "es_error": self.expected_shortfall_error,
        }


def bin_edges(low: float, high: float, bins: int = BINS) -> NDArray[np.float64]:
    """About `bins` equally wide bins from `low` to `high` with round limits"""
    raw = (high - low) / bins
    if not raw > 0:
        return np.array([low - 0.5, low + 0.5])
    power = 10.0 ** math.floor(math.log10(raw))
    width = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw * (1 - 1e-9))
    steps = np.arange(math.floor(low / width), math.ceil(high / width) + 1, dtype=np.float64)
    return np.multiply(steps, width, dtype=np.float64)


def _histogram(losses: NDArray[np.float64], weights: NDArray[np.float64] | None, edges: NDArray[np.float64]) -> list[float]:
    """Share of the trials per bin"""
    return (np.histogram(losses, edges, weights=weights)[0] / len(losses)).tolist()


def _probabilities(migrations: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Migration probabilities from sums over trials"""
    total = np.sum(migrations, axis=1, keepdims=True)
    return np.divide(migrations, total, out=np.zeros(np.shape(migrations)), where=total > 0)


def _finite(x: float) -> float | None:
    """`x` as a value of json, which has no nan"""
    return float(x) if math.isfinite(x) else None


class _Stopped(Exception):
    pass


def client_filter(search: str) -> re.Pattern[str] | None:
    """Pattern of the ids of clients or risk groups of a search, upper and lower case are the same.

    `*` stands for any characters and `?` for a single one. A search without them finds all ids
    that contain it.
    """
    search = search.strip()[:100]
    if not search:
        return None
    if "*" not in search and "?" not in search:
        search = f"*{search}*"
    parts = {"*": ".*", "?": "."}
    pattern = "".join(parts.get(c) or re.escape(c) for c in re.sub(r"\*+", "*", search))
    return re.compile(rf"(?:{pattern})\Z", re.IGNORECASE | re.DOTALL)


def batch_size(trials: int, rate: float, update_seconds: float) -> int:
    """Trials to simulate until the next update, full chunks.

    `trials` are simulated so far, at up to `rate` trials per second without the updates. The last
    update took `update_seconds`.
    """
    size = min(max(4 * CHUNK_SIZE, GROWTH * trials) if trials else CHUNK_SIZE, rate * BATCH_SECONDS)
    if trials:
        size = max(size, min(MAX_GROWTH * trials, rate * UPDATE_RATIO * update_seconds))
    return max(1, int(size) // CHUNK_SIZE) * CHUNK_SIZE


class Session:
    """A portfolio and its simulation in a background thread"""

    def __init__(self) -> None:
        # Commands (load, start, ...) run one after the other, `_lock` guards the fields below
        self._command = threading.Lock()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.portfolio: Portfolio | None = None
        self.name = ""
        self._reset(Settings())

    def _reset(self, settings: Settings) -> None:
        self.settings = settings
        self.status = "idle"
        self.error = ""
        self.refined = 0.0
        self._sim: Simulation | None = None
        self._shift: MeanShift | None = None
        # Sums over the tail per client, see `Simulation.tail_migrations`
        self._tail: NDArray[np.float64] | float = 0.0
        self._migrations: NDArray[np.float64] | float = 0.0
        self._seconds = 0.0
        self.history: list[Snapshot] = []
        self._edges = np.zeros(0)
        self._view: tuple[Simulation | None, int, dict[str, Any]] = (None, 0, {})
        self._scenario: dict[str, Any] | None = None

    # Commands

    def load(self, portfolio: Portfolio, name: str = "Portfolio") -> None:
        """Show another portfolio"""
        with self._command:
            self._halt()
            with self._lock:
                self.portfolio, self.name = portfolio, name
                self._ids = portfolio.borrower_ids
                self._expected_loss = portfolio.borrower_expected_loss
                self._value = portfolio.borrower_value
                self._deviation = np.sqrt(np.diag(portfolio.correlation))
                self._groups = portfolio.risk_group_ids
                index = {g: i for i, g in enumerate(self._groups)}
                self._group = np.array([index[g] for g in portfolio.borrower_risk_group])
                self._reset(self.settings)

    def load_csv(self, contents: Mapping[str, str], name: str = "Portfolio") -> None:
        """Show the portfolio given by the contents of the six csv files"""
        if missing := [f for f in CSV_FILES if not isinstance(contents.get(f), str)]:
            raise ValueError(f"missing files: {', '.join(missing)}")
        with tempfile.TemporaryDirectory() as path:
            for file in CSV_FILES:
                Path(path, file).write_text(contents[file], encoding="utf-8")
            try:
                portfolio = Portfolio.from_csv(path)
            except ValueError as e:
                # The temporary directory means nothing to the user
                raise ValueError(str(e).replace(f"{path}{os.sep}", "").replace(path, "csv files")) from None
        self.load(portfolio, name)

    def start(self, settings: Settings) -> None:
        """Start a new simulation"""
        with self._command:
            if self.portfolio is None:
                raise ValueError("load a portfolio first")
            self._halt()
            with self._lock:
                self._reset(settings)
            self._launch()

    def resume(self, trials: int) -> None:
        """Continue the simulation up to `trials` trials in total"""
        with self._command:
            if self._sim is None and self.status != "paused":
                raise ValueError("there is no simulation to continue")
            settings = replace(self.settings, trials=trials)
            if self._sim is not None and settings.trials < self._sim.num_trials:
                raise ValueError(f"{self._sim.num_trials:,} trials are already simulated")
            self._halt()
            with self._lock:
                self.settings = settings
            self._launch()

    def compare(self, scenario: Scenario) -> None:
        """Simulate the same trials in a scenario and compare the results"""
        with self._command:
            if self._sim is None or self.portfolio is None or self.status not in ("done", "paused"):
                raise ValueError("wait for the end of the simulation, or pause it")
            changed = scenario.apply(self.portfolio)
            self._thread = threading.Thread(target=self._compare, args=(changed, scenario, self.status), name="scenario", daemon=True)
            self.status, self.refined = "scenario", 0.0
            self._thread.start()

    def pause(self) -> None:
        """Stop as soon as the trials simulated since the last update are evaluated"""
        with self._command:
            self._halt()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the end of the simulation"""
        if self._thread is not None:
            self._thread.join(timeout)

    def _halt(self) -> None:
        self._stop.set()
        self.join()
        self._stop.clear()

    def _launch(self) -> None:
        self.status, self.error, self.refined = "running", "", 0.0
        self._thread = threading.Thread(target=self._run, name="simulation", daemon=True)
        self._thread.start()

    # Simulation thread

    def _run(self) -> None:
        try:
            done = self._simulate() and self._refine()
            self.status = "done" if done else "paused"
        except Exception as e:  # shown on the page, nobody waits for this thread
            with self._lock:
                self.status, self.error = "error", str(e)

    def _simulate(self) -> bool:
        """Simulate the missing trials, `False` if stopped before the end"""
        pf, cfg = self.portfolio, self.settings
        assert pf is not None
        if cfg.importance_sampling and self._shift is None:
            self.status = "calibrating"
            self._shift = pf.calibrate_shift(cfg.level, pilot_trials=20_000, chunk_size=CHUNK_SIZE, seed=cfg.seed)
            self.status = "running"
        # The highest rates so far, without the time per update that grows with the trials so far. If
        # the batches followed a rate that includes it, they would get smaller and smaller.
        # `rate` includes the contributions of the new trials, `step_rate` is only the simulation.
        rate = step_rate = update_seconds = 0.0
        while (n := self._sim.num_trials if self._sim else 0) < cfg.trials:
            if self._stop.is_set():
                return False
            start = time.perf_counter()
            end = min(n + (batch_size(n, rate, update_seconds) if rate else CHUNK_SIZE), cfg.trials)
            sim = self._sim
            # Large batches in several steps, to stop soon when paused
            while (done := sim.num_trials if sim else 0) < end and not (done > n and self._stop.is_set()):
                step_start = time.perf_counter()
                step = min(max(1, int(step_rate * BATCH_SECONDS) // CHUNK_SIZE) * CHUNK_SIZE, end - done)
                if sim is None:
                    sim = pf.simulate(step, chunk_size=CHUNK_SIZE, seed=cfg.seed, shift=self._shift)
                else:
                    sim = sim.extend(step)
                step_rate = max(step_rate, step / (time.perf_counter() - step_start))
            assert sim is not None
            simulated = time.perf_counter()
            es = sim.expected_shortfall(cfg.level)  # the first measure sorts the trials
            measured = time.perf_counter()
            # Every batch uses the value at risk known at the time, `_refine` corrects this
            tail, migrations = sim.tail_migrations(cfg.level, first_trial=n)
            tail, migrations = self._tail + tail, self._migrations + migrations
            contributed = time.perf_counter()
            rate = max(rate, (sim.num_trials - n) / (simulated - start + contributed - measured))
            total = tail.sum()
            scale = es / total if es > 0 and total > 0 else 1 / ((1 - cfg.level) * sim.num_trials)
            seconds = self._seconds + time.perf_counter() - start
            snapshot = Snapshot.of(sim, cfg.level, seconds, tail * scale)
            edges = bin_edges(float(sim.losses.min()), min(float(sim.losses.max()), 2 * es - snapshot.value_at_risk))
            with self._lock:
                self._sim, self._tail, self._migrations = sim, tail, migrations
                self._seconds, self._edges = seconds, edges
                self.history.append(snapshot)
                if len(self.history) > MAX_SNAPSHOTS:
                    self.history = self.history[:-1:2] + self.history[-1:]
            update_seconds = measured - simulated + time.perf_counter() - contributed
            if not self._update_details(final=False):
                return False
        return True

    def _update_details(self, final: bool) -> bool:
        """Details of the last snapshot, if it is time for them. In between, the snapshots keep the
        previous ones. `False` if stopped before the end"""
        sim = self._sim
        assert sim is not None
        n = sim.num_trials
        if self.history[-1].details is None and len(self.history) > 1:
            self._change_last(details=self.history[-2].details)
        details = self.history[-1].details
        known = details.trials if details else 0
        if known == n or not final and (n < DETAILS_GROWTH * known or n == self.settings.trials):
            return True

        self.refined, self.status = 0.0, "incremental"
        try:
            values, errors = sim.incremental_value_at_risk_with_error(self.settings.level, callback=self._progress)
            # The final ones are computed together with the contributions, see `_refine`
            tail = (details.tail if details else None) if final else self._tail_pass(sim)[2]
        except _Stopped:
            return False
        factors, baseline, factor_mean = sim.factor_contributions(self.settings.level)
        self._change_last(
            details=Details(
                trials=n,
                incremental=values,
                incremental_error=errors,
                factor_mean=factor_mean,
                factors=factors,
                baseline=baseline,
                group=sim.risk_group_contributions(self.settings.level),
                migrations=_probabilities(self._migrations),
                tail=tail,
            )
        )
        self.status = "running"
        return True

    def _progress(self, share: float) -> None:
        self.refined = share
        if self._stop.is_set():
            raise _Stopped

    def _change_last(self, **changes: Any) -> None:
        with self._lock:
            self.history[-1] = replace(self.history[-1], **changes)

    def _refine(self) -> bool:
        """Exact contributions with the final value at risk for all trials"""
        sim, level = self._sim, self.settings.level
        assert sim is not None
        if not self._update_details(final=True):
            return False
        if self.history[-1].final:
            return True
        self.refined, self.status = 0.0, "refining"
        try:
            losses, migrations, tail = self._tail_pass(sim)
        except _Stopped:
            return False
        self._tail, self._migrations = losses, migrations
        details = self.history[-1].details
        assert details is not None
        self._change_last(
            details=replace(details, migrations=_probabilities(migrations), tail=tail),
            contributions=losses / ((1 - level) * sim.num_trials),
            final=True,
        )
        return True

    def _tail_pass(self, sim: Simulation) -> tuple[NDArray[np.float64], NDArray[np.float64], Tail]:
        """Simulate all trials again for the sums over the tail and its profile, see `Simulation.tail_profile`"""
        level, total = self.settings.level, sim.num_trials
        trials = sim.tail_trials(level)
        count = len(trials)
        part = np.zeros(total, dtype=np.uint16)
        part[trials] = np.arange(count) * min(TAIL_PARTS, count) // count
        step = math.ceil(total / 50 / CHUNK_SIZE) * CHUNK_SIZE
        sums: list[NDArray[np.float64]] = []
        for first in range(0, total, step):
            self._progress(first / total)
            more = sim.tail_profile(level, part, first_trial=first, num_trials=min(step, total - first))
            sums = [a + b for a, b in zip(sums, more)] if sums else list(more)
        losses, migrations, profile, weights = sums
        clients = profile / weights
        return losses, migrations, Tail(trials=count, portfolio=clients.sum(axis=0), clients=clients)

    # Scenario thread

    def _compare(self, changed: Portfolio, scenario: Scenario, status: str) -> None:
        try:
            result = self._scenario_result(changed, scenario)
            with self._lock:
                self._scenario = result or self._scenario
                self.status = status
        except Exception as e:  # shown on the page, nobody waits for this thread
            with self._lock:
                self.status, self.error = "error", str(e)

    def _scenario_result(self, changed: Portfolio, scenario: Scenario) -> dict[str, Any] | None:
        """Results before and after, `None` if stopped before the end"""
        base, pf, cfg = self._sim, self.portfolio, self.settings
        assert base is not None and pf is not None
        total = base.num_trials
        part = math.ceil(total / 20 / CHUNK_SIZE) * CHUNK_SIZE
        sim: Simulation | None = None
        while (n := sim.num_trials if sim else 0) < total:
            if self._stop.is_set():
                return None
            batch = min(part, total - n)
            # The same random numbers as those of `base`
            sim = sim.extend(batch) if sim else changed.simulate(batch, chunk_size=CHUNK_SIZE, seed=cfg.seed, shift=self._shift)
            self.refined = (n + batch) / total
        assert sim is not None

        def results(pf: Portfolio, sim: Simulation) -> dict[str, float]:
            return {
                "value": float(pf.borrower_value.sum()),
                "expected_loss": pf.expected_loss,
                "std_dev": sim.std_dev,
                "var": sim.value_at_risk(cfg.level),
                "es": sim.expected_shortfall(cfg.level),
            }

        before, after = results(pf, base), results(changed, sim)
        edges = bin_edges(
            float(min(base.losses.min(), sim.losses.min())),
            max(min(float(s.losses.max()), 2 * r["es"] - r["var"]) for s, r in ((base, before), (sim, after))),
        )
        return {
            "trials": total,
            "level": cfg.level,
            "changes": {
                "clients": dict(scenario.clients),
                "factor": scenario.factor,
                "shock": scenario.shock,
                "correlated": scenario.correlated,
                "downgrade": scenario.downgrade,
            },
            "before": before,
            "after": after,
            "errors": change_errors(base, sim, cfg.level),
            "edges": edges.tolist(),
            "mass_before": _histogram(base.losses, base.weights, edges),
            "mass_after": _histogram(sim.losses, sim.weights, edges),
        }

    # State for the page

    def state(
        self,
        trials: int | None = None,
        rank: str = "contribution",
        search: str = "",
        client: str | None = None,
        group_search: str = "",
        group: str | None = None,
    ) -> dict[str, Any]:
        """Everything the page shows, as of the snapshot closest to `trials` (default: the last).

        The clients are the first ones by `rank` out of those that match `search`, see
        `client_filter`. `client` is the id of the one to show the details of.
        `group_search` and `group` are the same for the risk groups.
        """
        with self._lock:
            cfg, pf, history, sim, edges = self.settings, self.portfolio, self.history, self._sim, self._edges
            out: dict[str, Any] = {
                "status": self.status,
                "error": self.error,
                "refined": self.refined,
                "settings": {
                    "trials": cfg.trials,
                    "level": cfg.level,
                    "seed": cfg.seed,
                    "importance_sampling": cfg.importance_sampling,
                },
                "portfolio": None,
                "history": [s.statistics() for s in history],
                "view": None,
                "scenario": self._scenario,
            }
            if pf is None:
                return out
            out["portfolio"] = {
                "name": self.name,
                "borrowers": pf.num_borrowers,
                "risk_groups": pf.num_risk_groups,
                "risk_factors": pf.num_risk_factors,
                "expected_loss": pf.expected_loss,
                "value": float(self._value.sum()),
            }
            snapshot = self._snapshot(trials)
            if sim is None or snapshot is None:
                return out
            view = {
                "trials": snapshot.trials,
                **self._clients(snapshot, rank, client_filter(search)),
                "details_trials": snapshot.details.trials if snapshot.details else 0,
                "final": snapshot.final,
                "measures": [m.to_json() for m in snapshot.measures],
                "sources": self._sources(snapshot),
                **self._risk_groups(snapshot, client_filter(group_search)),
                "points": self._points(snapshot),
                "client": self._client(snapshot, client) if client in self._ids else None,
                "group": self._risk_group(snapshot, group) if group in self._groups else None,
            }
        out["view"] = view | self._histograms(sim, snapshot, edges)
        return out

    def _snapshot(self, trials: int | None) -> Snapshot | None:
        if not self.history or trials is None:
            return self.history[-1] if self.history else None
        return min(self.history, key=lambda s: abs(s.trials - trials))

    def _columns(self, snapshot: Snapshot) -> dict[str, NDArray[np.float64] | None]:
        """Results per client"""
        details = snapshot.details
        return {
            "contribution": snapshot.contributions,
            "incremental": details.incremental if details else None,
            "incremental_error": details.incremental_error if details else None,
            "expected_loss": self._expected_loss,
            "value": self._value,
        }

    def _found(self, snapshot: Snapshot, rank: str, pattern: re.Pattern[str] | None) -> list[tuple[int, int]]:
        """Position by `rank` and index of the clients that match"""
        columns = self._columns(snapshot)
        if rank not in RANKS:
            raise ValueError(f"rank must be one of {', '.join(RANKS)}")
        by = columns[rank]
        order = np.arange(len(self._ids)) if by is None else np.argsort(-by, kind="stable")
        return [(i, b) for i, b in enumerate(order.tolist(), 1) if pattern is None or pattern.match(self._ids[b])]

    def _clients(self, snapshot: Snapshot, rank: str, pattern: re.Pattern[str] | None) -> dict[str, Any]:
        found = self._found(snapshot, rank, pattern)
        shown = found[: TOP_CLIENTS if pattern is None else MAX_FOUND]
        columns = self._columns(snapshot)
        return {
            "clients": [
                {"position": i, "id": self._ids[b]}
                | {name: None if c is None else _finite(c[b]) for name, c in columns.items()}
                for i, b in shown
            ],
            "found": len(found),
            "found_contribution": float(snapshot.contributions[[b for _, b in found]].sum()),
        }

    def clients_csv(self, trials: int | None = None, rank: str = "contribution", search: str = "") -> str:
        """Table of all clients that match `search`, see `state`"""
        with self._lock:
            snapshot = self._snapshot(trials)
            if snapshot is None:
                raise ValueError("there are no results yet")
            es = snapshot.expected_shortfall
            columns = {
                "es_contribution": snapshot.contributions,
                "es_share": snapshot.contributions / es if es > 0 else np.full(len(self._ids), np.nan),
            }
            if snapshot.details:
                columns["incremental_var"] = snapshot.details.incremental
                columns["incremental_var_error"] = snapshot.details.incremental_error
            columns |= {"expected_loss": self._expected_loss, "current_value": self._value}
            found = self._found(snapshot, rank, client_filter(search))
            ids, groups = self._ids, [self._groups[g] for g in self._group.tolist()]
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["borrower_id", "risk_group", *columns])
        for _, b in found:
            values = (_finite(c[b]) for c in columns.values())
            writer.writerow([ids[b], groups[b], *("" if x is None else x for x in values)])
        return out.getvalue()

    def _sources(self, snapshot: Snapshot) -> dict[str, Any] | None:
        """Expected shortfall by source of risk.

        The sources are the baseline and the risk factors (see `Simulation.factor_contributions`),
        the risk groups (see `Simulation.risk_group_contributions`), and the rest, which is due to
        single clients.
        """
        details = snapshot.details
        if not details:
            return None
        by_factor, baseline, group = details.factors.sum(axis=0), float(details.baseline.sum()), float(details.group.sum())
        return {
            "baseline": baseline,
            "factors": by_factor.tolist(),
            "group": group,
            "specific": float(snapshot.contributions.sum()) - baseline - float(by_factor.sum()) - group,
            "factor_mean": (details.factor_mean / self._deviation).tolist(),
        }

    def _group_rows(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        """Sums over the clients of every risk group"""
        size = np.bincount(self._group).tolist()
        risk, value = (np.bincount(self._group, x).tolist() for x in (snapshot.contributions, self._value))
        return [
            {"id": name, "clients": n, "contribution": r, "value": v} for name, n, r, v in zip(self._groups, size, risk, value)
        ]

    def _risk_groups(self, snapshot: Snapshot, pattern: re.Pattern[str] | None) -> dict[str, Any]:
        """The risk groups with the most risk out of those that match"""
        found = [g for g in self._group_rows(snapshot) if pattern is None or pattern.match(g["id"])]
        found.sort(key=lambda g: -g["contribution"])
        return {
            "groups": found[:MAX_GROUPS],
            "groups_found": len(found),
            "groups_found_contribution": sum(g["contribution"] for g in found),
        }

    def _risk_group(self, snapshot: Snapshot, group: str) -> dict[str, Any]:
        """Everything about one risk group"""
        assert self.portfolio is not None
        index = self._groups.index(group)
        members = np.flatnonzero(self._group == index)
        members = members[np.argsort(-snapshot.contributions[members], kind="stable")]
        rows, columns, details = self._group_rows(snapshot), self._columns(snapshot), snapshot.details
        correlation = self.portfolio.risk_group_correlation(group)
        order = [g for g in np.argsort(-correlation, kind="stable").tolist() if g != index]
        sources = None
        if details:
            factors, baseline = details.factors[members], float(details.baseline[members].sum())
            common = float(details.group[members].sum())
            # Factors without any weight in the group are left out
            sources = {
                "baseline": baseline,
                "factors": [{"factor": k, "risk": float(factors[:, k].sum())} for k in np.flatnonzero(factors.any(axis=0)).tolist()],
                "group": common,
                "specific": rows[index]["contribution"] - baseline - float(factors.sum()) - common,
            }
        return {
            **rows[index],
            "position": 1 + sum(g["contribution"] > rows[index]["contribution"] for g in rows),
            "expected_loss": float(self._expected_loss[members].sum()),
            "members": [
                {"id": self._ids[b]} | {name: None if c is None else _finite(c[b]) for name, c in columns.items()}
                for b in members.tolist()
            ],
            "related": [rows[g] | {"correlation": float(correlation[g])} for g in order[:MAX_CORRELATED_GROUPS]],
            "sources": sources,
            "tail": self._tail_losses(details, members),
        }

    def _points(self, snapshot: Snapshot) -> dict[str, Any]:
        """Risk contribution and current value of the clients, the ones with the most risk if there
        are too many"""
        risk = snapshot.contributions
        shown = np.arange(len(risk))
        if len(risk) > MAX_POINTS:
            shown = np.sort(np.argpartition(-risk, MAX_POINTS)[:MAX_POINTS])
        return {
            "ids": [self._ids[b] for b in shown.tolist()],
            "contribution": risk[shown].tolist(),
            "value": self._value[shown].tolist(),
        }

    def _client(self, snapshot: Snapshot, client: str) -> dict[str, Any]:
        """Everything about one client"""
        assert self.portfolio is not None
        b = self._ids.index(client)
        data = self.portfolio.borrower(client)
        assert isinstance(data.risk_factors, Mapping)
        exposures = np.asarray(data.valuations, dtype=np.float64)
        valuations = exposures.sum(axis=0)
        details = snapshot.details
        correlation = self.portfolio.asset_correlation(client)
        others = np.arange(len(self._ids)) != b
        members = np.flatnonzero(others & (self._group == self._group[b]))
        members = members[np.argsort(-snapshot.contributions[members], kind="stable")]
        related = np.flatnonzero(others)
        related = related[np.argsort(-correlation[related], kind="stable")]

        def listed(clients: NDArray[np.intp]) -> list[dict[str, Any]]:
            return [
                {
                    "id": self._ids[i],
                    "risk_group": self._groups[self._group[i]],
                    "correlation": float(correlation[i]),
                    "contribution": float(snapshot.contributions[i]),
                    "value": float(self._value[i]),
                }
                for i in clients.tolist()
            ]

        return {
            "id": client,
            "members": listed(members[:MAX_MEMBERS]),
            "related": listed(related[:MAX_RELATED]),
            "risk_group": data.risk_group,
            "group_clients": int(np.count_nonzero(self._group == self._group[b])),
            "position": 1 + int(np.count_nonzero(snapshot.contributions > snapshot.contributions[b])),
            "rating": data.rating,
            "exposures": len(exposures),
            **{name: None if c is None else _finite(c[b]) for name, c in self._columns(snapshot).items()},
            "factors": [
                {"factor": k, "weight": w, "risk": float(details.factors[b, k]) if details else None}
                for k, w in sorted(data.risk_factors.items())
            ],
            "r2": data.r2,
            "baseline": float(details.baseline[b]) if details else None,
            "group": float(details.group[b]) if details else None,
            "specific": float(snapshot.contributions[b] - details.baseline[b] - details.factors[b].sum() - details.group[b])
            if details
            else None,
            "ratings": [
                {
                    "probability": float(p),
                    "tail_probability": float(details.migrations[b, k]) if details else None,
                    "loss": float(valuations[data.rating] - v),
                }
                for k, (p, v) in enumerate(zip(np.asarray(data.transition_probabilities), valuations))
            ],
            "tail": self._tail_losses(details, np.array([b])),
        }

    @staticmethod
    def _tail_losses(details: Details | None, clients: NDArray[np.intp]) -> dict[str, Any] | None:
        """Losses of the sum of some clients beyond the value at risk"""
        if details is None or details.tail is None:
            return None
        tail = details.tail
        return {
            "trials": tail.trials,
            "portfolio": tail.portfolio.tolist(),
            "loss": tail.clients[clients].sum(axis=0).tolist(),
        }

    def _histograms(self, sim: Simulation, snapshot: Snapshot, edges: NDArray[np.float64]) -> dict[str, Any]:
        """Distribution of the trials of a snapshot and its tail, kept for the next request"""
        cached_sim, cached_trials, histograms = self._view
        trials = snapshot.trials
        if cached_sim is not sim or cached_trials != trials:
            losses = sim.losses[:trials]
            weights = None if sim.weights is None else sim.weights[:trials]
            above = losses > edges[-1]
            beyond = float(np.count_nonzero(above) if weights is None else weights[above].sum()) / trials
            largest = float(losses.max())
            tail_edges = bin_edges(snapshot.measures[0].value_at_risk, largest)
            histograms = {
                "histogram": {"edges": edges.tolist(), "mass": _histogram(losses, weights, edges), "beyond": beyond, "max": largest},
                "tail": {"edges": tail_edges.tolist(), "mass": _histogram(losses, weights, tail_edges), "beyond": 0.0, "max": largest},
            }
            self._view = (sim, trials, histograms)
        return histograms


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if not self._allowed():
            return
        if url.path == "/":
            page = files(__package__).joinpath("dashboard.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
        elif url.path in ("/api/state", "/api/clients.csv"):
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            session = self.server.session
            try:
                trials = int(query["trials"]) if "trials" in query else None
                rank, search = query.get("rank", "contribution"), query.get("search", "")
                if url.path == "/api/state":
                    self._json(200, session.state(
                        trials, rank, search, query.get("client"), query.get("group_search", ""), query.get("group")
                    ))
                else:
                    self._send(200, session.clients_csv(trials, rank, search).encode(), "text/csv; charset=utf-8")
            except ValueError as e:
                self._json(400, {"error": str(e)})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        # Browsers do not send json to another site without asking it first, which is not answered
        # here. So no other web page can control the dashboard.
        if not self._allowed():
            return
        length = self.headers.get("Content-Length", "")
        if self.headers.get_content_type() != "application/json" or not length.isdecimal() or int(length) > MAX_UPLOAD:
            self.close_connection = True
            self._json(400, {"error": "json of at most 1 GB expected"})
            return
        try:
            data = json.loads(self.rfile.read(int(length)))
            if not isinstance(data, dict):
                raise ValueError("json object expected")
            self._command(urlsplit(self.path).path, data)
        except (ValueError, TypeError, KeyError) as e:
            self._json(400, {"error": str(e)})
        else:
            self._json(200, {})

    def _command(self, path: str, data: dict[str, Any]) -> None:
        session = self.server.session
        if path == "/api/load":
            if data.get("demo"):
                session.load(Portfolio.synthetic(), "Demo portfolio (random data)")
            else:
                contents = data.get("files")
                if not isinstance(contents, dict):
                    raise ValueError("files expected")
                session.load_csv(contents, str(data.get("name") or "Portfolio"))
        elif path == "/api/start":
            if isinstance(data.get("level"), int):
                data["level"] = float(data["level"])
            session.start(Settings(**data))
        elif path == "/api/resume":
            session.resume(data["trials"])
        elif path == "/api/scenario":
            session.compare(Scenario(**data))
        elif path == "/api/pause":
            session.pause()
        else:
            raise ValueError(f"unknown command {path}")

    def _allowed(self) -> bool:
        """Refuse requests for other host names, which a web page could point to this computer"""
        host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
        if self.server.local_only and host not in ("localhost", "127.0.0.1", "::1"):
            self.close_connection = True
            self._json(403, {"error": "unknown host"})
            return False
        return True

    def _json(self, status: int, data: dict[str, Any]) -> None:
        self._send(status, json.dumps(data, allow_nan=False).encode(), "application/json")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], session: Session) -> None:
        self.session = session
        self.local_only = address[0] in ("localhost", "127.0.0.1")
        super().__init__(address, _Handler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        # A closed browser tab is not an error
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


def make_server(session: Session, host: str = "127.0.0.1", port: int = 8050) -> ThreadingHTTPServer:
    """Server of the page and its data, `port` 0 picks a free one. Run it with `serve_forever()`"""
    return _Server((host, port), session)


def serve(
    portfolio: Portfolio | str | PathLike[str] | None = None,
    settings: Settings | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8050,
    open_browser: bool = True,
) -> None:
    """Show the dashboard until Ctrl-C.

    `portfolio` is a portfolio or a directory with its csv files, which is simulated right away.
    Without it, the data can be loaded on the page. There is no login: with another `host` than
    this computer, everybody in the network can see the portfolio.
    """
    session = Session()
    if portfolio is not None:
        if isinstance(portfolio, Portfolio):
            session.load(portfolio)
        else:
            session.load(Portfolio.from_csv(portfolio), Path(portfolio).resolve().name)
    with make_server(session, host, port) as server:
        if portfolio is not None:
            session.start(settings or Settings())
        elif settings is not None:
            session.settings = settings
        url = f"http://{host}:{server.server_address[1]}"
        print(f"Dashboard on {url} (stop with Ctrl-C)", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
        session.pause()


def main(argv: Sequence[str] | None = None) -> None:
    """Command line of the dashboard"""
    default = Settings()
    parser = argparse.ArgumentParser(prog="cpm-dashboard", description="Live dashboard of a credit portfolio simulation")
    parser.add_argument("input", nargs="?", help="directory with the csv files of the portfolio (or load them on the page)")
    parser.add_argument("--trials", type=int, default=default.trials, help="number of trials (default: %(default)s)")
    parser.add_argument("--level", type=float, default=default.level, help="level of VaR and expected shortfall (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=default.seed, help="seed of the random numbers (default: %(default)s)")
    parser.add_argument("--importance-sampling", action="store_true", help="more accurate tail with the same number of trials")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on; there is no login (default: %(default)s)")
    parser.add_argument("--port", type=int, default=8050, help="port to listen on (default: %(default)s)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)
    try:
        settings = Settings(
            trials=args.trials, level=args.level, seed=args.seed, importance_sampling=args.importance_sampling
        )
        serve(args.input, settings, host=args.host, port=args.port, open_browser=not args.no_browser)
    except (ValueError, OSError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
