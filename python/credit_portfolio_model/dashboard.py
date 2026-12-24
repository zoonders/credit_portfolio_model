"""Live dashboard of a simulation in the browser: largest clients and loss distribution.

    python -m credit_portfolio_model.dashboard ../data/sample

The simulation runs in batches of growing size. After every batch the page shows the loss
distribution, the risk measures and the clients with the largest risk contributions of all trials
so far, so it is visible how the results settle with the number of trials. The trials are the same
as those of `Portfolio.simulate` with the same seed and chunk size, whatever the batches are.

The server only uses the standard library and listens on this computer only by default.
"""

import argparse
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

__all__ = ["CHUNK_SIZE", "CSV_FILES", "Session", "Settings", "Snapshot", "main", "make_server", "serve"]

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
MAX_FOUND = 200
"""Most clients listed by a search"""
BINS = 60
BATCH_SECONDS = 0.4
"""Longest time between two updates the batch size aims at"""
GROWTH = 0.1
"""Size of a batch relative to the trials so far"""
INCREMENTAL_GROWTH = 4
"""The incremental value at risk is updated when the trials grew by this factor, and at the end"""
Z95 = 1.959964
"""Quantile of the normal distribution for 95% confidence intervals"""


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
    incremental: NDArray[np.float64] | None = None
    """Incremental value at risk per borrower"""
    incremental_trials: int = 0
    """Number of trials `incremental` is based on, which is not updated in every snapshot"""
    final: bool = False
    """The contributions use the final value at risk for all trials, not the one at the time"""

    @classmethod
    def of(cls, sim: Simulation, level: float, seconds: float, contributions: NDArray[np.float64]) -> "Snapshot":
        losses, n = sim.losses, sim.num_trials
        weights = 1.0 if sim.weights is None else sim.weights
        var, es = sim.value_at_risk(level), sim.expected_shortfall(level)
        root = math.sqrt(n)
        # Standard error of the simulated probability to exceed the VaR, as a shift of its level
        shift = Z95 * float(np.std(weights * (losses >= var))) / root
        low, high = level - shift, level + shift
        return cls(
            trials=n,
            seconds=seconds,
            mean=sim.mean,
            mean_error=float(np.std(weights * losses)) / root,
            std_dev=sim.std_dev,
            value_at_risk=var,
            value_at_risk_interval=(
                sim.value_at_risk(low) if low > 0 else None,
                # Needs at least one trial beyond the limit
                sim.value_at_risk(high) if (1 - high) * n >= 1 else None,
            ),
            expected_shortfall=es,
            expected_shortfall_error=float(np.std(weights * np.maximum(losses - var, 0))) / (1 - level) / root,
            contributions=contributions,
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


class _Stopped(Exception):
    pass


def client_filter(search: str) -> re.Pattern[str] | None:
    """Pattern of the client ids of a search, upper and lower case are the same.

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
        self._tail: NDArray[np.float64] | float = 0.0
        self._seconds = 0.0
        self.history: list[Snapshot] = []
        self._edges = np.zeros(0)
        self._view: tuple[Simulation | None, int, dict[str, Any]] = (None, 0, {})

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

    def pause(self) -> None:
        """Stop after the current batch"""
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
        rate = math.inf
        while (n := self._sim.num_trials if self._sim else 0) < cfg.trials:
            if self._stop.is_set():
                return False
            start = time.perf_counter()
            chunks = max(1, int(min(max(4 * CHUNK_SIZE, GROWTH * n) if n else CHUNK_SIZE, rate * BATCH_SECONDS)) // CHUNK_SIZE)
            batch = min(chunks * CHUNK_SIZE, cfg.trials - n)
            if self._sim is None:
                sim = pf.simulate(batch, chunk_size=CHUNK_SIZE, seed=cfg.seed, shift=self._shift)
            else:
                sim = self._sim.extend(batch)
            # Every batch uses the value at risk known at the time, `_refine` corrects this
            tail = self._tail + sim.tail_losses(cfg.level, first_trial=n)
            es, total = sim.expected_shortfall(cfg.level), tail.sum()
            scale = es / total if es > 0 and total > 0 else 1 / ((1 - cfg.level) * sim.num_trials)
            seconds = self._seconds + time.perf_counter() - start
            snapshot = Snapshot.of(sim, cfg.level, seconds, tail * scale)
            edges = bin_edges(float(sim.losses.min()), min(float(sim.losses.max()), 2 * es - snapshot.value_at_risk))
            with self._lock:
                self._sim, self._tail, self._seconds, self._edges = sim, tail, seconds, edges
                self.history.append(snapshot)
                if len(self.history) > MAX_SNAPSHOTS:
                    self.history = self.history[:-1:2] + self.history[-1:]
            rate = batch / (time.perf_counter() - start)
            if not self._update_incremental(final=False):
                return False
        return True

    def _update_incremental(self, final: bool) -> bool:
        """Incremental value at risk of the last snapshot, if it is time for it. In between, the
        snapshots keep the previous values. `False` if stopped before the end"""
        sim = self._sim
        assert sim is not None
        n = sim.num_trials
        if self.history[-1].incremental_trials == 0 and len(self.history) > 1:
            previous = self.history[-2]
            self._change_last(incremental=previous.incremental, incremental_trials=previous.incremental_trials)
        known = self.history[-1].incremental_trials
        if known == n or not final and (n < INCREMENTAL_GROWTH * known or n == self.settings.trials):
            return True

        def callback(share: float) -> None:
            self.refined = share
            if self._stop.is_set():
                raise _Stopped

        self.refined, self.status = 0.0, "incremental"
        try:
            values = sim.incremental_value_at_risk(self.settings.level, callback=callback)
        except _Stopped:
            return False
        self._change_last(incremental=values, incremental_trials=n)
        self.status = "running"
        return True

    def _change_last(self, **changes: Any) -> None:
        with self._lock:
            self.history[-1] = replace(self.history[-1], **changes)

    def _refine(self) -> bool:
        """Exact contributions with the final value at risk for all trials"""
        sim, level = self._sim, self.settings.level
        assert sim is not None
        if not self._update_incremental(final=True):
            return False
        if self.history[-1].final:
            return True
        self.refined, self.status = 0.0, "refining"
        total = sim.num_trials
        part = math.ceil(total / 50 / CHUNK_SIZE) * CHUNK_SIZE
        tail = np.zeros(len(self._ids))
        for first in range(0, total, part):
            if self._stop.is_set():
                return False
            tail += sim.tail_losses(level, first_trial=first, num_trials=min(part, total - first))
            self.refined = min(1.0, (first + part) / total)
        self._tail = tail
        self._change_last(contributions=tail / ((1 - level) * total), final=True)
        return True

    # State for the page

    def state(self, trials: int | None = None, rank: str = "contribution", search: str = "") -> dict[str, Any]:
        """Everything the page shows, as of the snapshot closest to `trials` (default: the last).

        The clients are the first ones by `rank` out of those that match `search`, see
        `client_filter`.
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
            snapshot = None
            if sim is not None and history:
                snapshot = history[-1] if trials is None else min(history, key=lambda s: abs(s.trials - trials))
            clients = self._clients(snapshot, rank, client_filter(search))
        if sim is None or snapshot is None:
            return out
        out["view"] = {
            "trials": snapshot.trials,
            **clients,
            "incremental_trials": snapshot.incremental_trials,
            "final": snapshot.final,
            "histogram": self._histogram(sim, snapshot.trials, edges),
        }
        return out

    def _clients(self, snapshot: Snapshot | None, rank: str, pattern: re.Pattern[str] | None) -> dict[str, Any]:
        if snapshot is None:
            return {}
        columns: dict[str, NDArray[np.float64] | None] = {
            "contribution": snapshot.contributions,
            "incremental": snapshot.incremental,
            "expected_loss": self._expected_loss,
            "value": self._value,
        }
        if rank not in columns:
            raise ValueError(f"rank must be one of {', '.join(columns)}")
        by = columns[rank]
        order = np.arange(len(self._ids)) if by is None else np.argsort(-by, kind="stable")
        found = [(i, b) for i, b in enumerate(order.tolist(), 1) if pattern is None or pattern.match(self._ids[b])]
        shown = found[: TOP_CLIENTS if pattern is None else MAX_FOUND]
        return {
            "clients": [
                {"position": i, "id": self._ids[b]}
                | {name: None if c is None else float(c[b]) for name, c in columns.items()}
                for i, b in shown
            ],
            "found": len(found),
            "found_contribution": float(snapshot.contributions[[b for _, b in found]].sum()),
        }

    def _histogram(self, sim: Simulation, trials: int, edges: NDArray[np.float64]) -> dict[str, Any]:
        """Distribution of the first `trials` trials, kept for the next request"""
        cached_sim, cached_trials, histogram = self._view
        if cached_sim is not sim or cached_trials != trials:
            losses = sim.losses[:trials]
            weights = None if sim.weights is None else sim.weights[:trials]
            mass = np.histogram(losses, edges, weights=weights)[0] / trials
            above = losses > edges[-1]
            beyond = float(np.count_nonzero(above) if weights is None else weights[above].sum()) / trials
            histogram = {"edges": edges.tolist(), "mass": mass.tolist(), "beyond": beyond, "max": float(losses.max())}
            self._view = (sim, trials, histogram)
        return histogram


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
        elif url.path == "/api/state":
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                trials = int(query["trials"]) if "trials" in query else None
                self._json(200, self.server.session.state(trials, query.get("rank", "contribution"), query.get("search", "")))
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
