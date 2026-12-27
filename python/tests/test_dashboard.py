import csv
import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

import credit_portfolio_model as cpm
from credit_portfolio_model import dashboard
from credit_portfolio_model._analysis import change_errors
from credit_portfolio_model.dashboard import CHUNK_SIZE, CSV_FILES, Scenario, Session, Settings

SAMPLE = Path(__file__).parents[2] / "data" / "sample"
CONTENTS = {f: (SAMPLE / f).read_text() for f in CSV_FILES}


@pytest.fixture(scope="module")
def sample():
    return cpm.Portfolio.from_csv(SAMPLE)


def finished(portfolio, **settings):
    session = Session()
    session.load(portfolio)
    session.start(Settings(**settings))
    session.join()
    assert (session.status, session.error) == ("done", "")
    return session


@pytest.mark.parametrize("importance_sampling", [False, True])
def test_extend_equals_a_single_run(sample, importance_sampling):
    shift = sample.calibrate_shift(0.99, pilot_trials=20_000) if importance_sampling else None
    first = sample.simulate(2_000, chunk_size=500, seed=3, shift=shift)
    sim = first.extend(1_500).extend(1_200)
    once = sample.simulate(4_700, chunk_size=500, seed=3, shift=shift)
    assert (first.num_trials, sim.num_trials) == (2_000, 4_700)
    np.testing.assert_array_equal(sim.losses, once.losses)
    if importance_sampling:
        np.testing.assert_array_equal(sim.weights, once.weights)
    np.testing.assert_allclose(sim.borrower_expected_loss, once.borrower_expected_loss, rtol=1e-12)
    assert sim.expected_shortfall(0.99) == once.expected_shortfall(0.99)

    # Also the contributions, in one or in several parts
    expected = once.es_contributions(0.99).values
    np.testing.assert_allclose(sim.es_contributions(0.99).values, expected, rtol=1e-12)
    parts = sim.tail_losses(0.99, num_trials=3_000) + sim.tail_losses(0.99, first_trial=3_000)
    np.testing.assert_allclose(parts / (0.01 * 4_700), expected, rtol=1e-12)

    with pytest.raises(ValueError, match="multiple of chunk_size"):
        sim.extend(500)
    with pytest.raises(ValueError, match="num_trials"):
        first.extend(0)
    for trials in ({"first_trial": 100}, {"num_trials": 700}):
        with pytest.raises(ValueError, match="full chunks"):
            sim.tail_losses(0.99, **trials)
    for trials in ({"first_trial": 5_000}, {"num_trials": 5_000}, {"num_trials": 0}):
        with pytest.raises(ValueError, match="not a part"):
            sim.tail_losses(0.99, **trials)


def test_borrower_value(sample):
    value = dict(zip(sample.borrower_ids, sample.borrower_value))
    assert value["B01"] == 100_000
    assert value["B02"] == 891_000  # two exposures, valued in the current rating 1


def test_dashboard_equals_a_single_run(sample):
    session = finished(sample, trials=100_000, level=0.99, seed=5)
    sim = sample.simulate(100_000, chunk_size=CHUNK_SIZE, seed=5)
    last = session.history[-1]
    assert last.final
    assert last.value_at_risk == sim.value_at_risk(0.99)
    np.testing.assert_allclose(last.contributions, sim.es_contributions(0.99).values, rtol=1e-9)
    assert last.details.trials == 100_000
    np.testing.assert_array_equal(last.details.incremental, sim.incremental_value_at_risk(0.99))
    # Updated now and then before
    updates = [s.details.trials for s in session.history]
    assert updates == sorted(updates) and updates[0] == CHUNK_SIZE and 3 <= len(set(updates)) <= 6

    trials = [s.trials for s in session.history]
    assert trials == sorted(set(trials))
    assert trials[0] == CHUNK_SIZE and trials[-1] == 100_000 and len(trials) > 10

    # Earlier states can be shown again
    early = trials[3]
    view = session.state(early + 1)["view"]
    assert view["trials"] == early
    edges = np.array(view["histogram"]["edges"])
    np.testing.assert_allclose(view["histogram"]["mass"], np.histogram(sim.losses[:early], edges)[0] / early)
    assert sum(view["histogram"]["mass"]) + view["histogram"]["beyond"] == pytest.approx(1)
    assert session.history[3].mean == pytest.approx(sim.losses[:early].mean())


def test_top_clients(sample):
    session = finished(sample, trials=20_000)
    for rank, values in (
        ("contribution", session.history[-1].contributions),
        ("incremental", session.history[-1].details.incremental),
        ("expected_loss", sample.borrower_expected_loss),
        ("value", sample.borrower_value),
    ):
        clients = session.state(rank=rank)["view"]["clients"]
        order = np.argsort(-values, kind="stable")[: dashboard.TOP_CLIENTS]
        assert [c["id"] for c in clients] == [sample.borrower_ids[b] for b in order]
        assert [c[rank] for c in clients] == list(values[order])
        # A search keeps the order and the position among all clients
        view = session.state(rank=rank, search="b?1")["view"]
        expected = [(i, sample.borrower_ids[b]) for i, b in enumerate(order, 1) if sample.borrower_ids[b] in ("B01", "B11")]
        assert [(c["position"], c["id"]) for c in view["clients"]] == expected
        assert view["found"] == 2
        members = [sample.borrower_ids.index(b) for b in ("B01", "B11")]
        assert view["found_contribution"] == pytest.approx(session.history[-1].contributions[members].sum())
    assert session.state(search="nothing")["view"]["clients"] == []
    with pytest.raises(ValueError, match="rank"):
        session.state(rank="id")


def test_sources_of_risk(sample):
    session = finished(sample, trials=50_000, level=0.99)
    last = session.history[-1]
    view = session.state()["view"]
    sources = view["sources"]
    total = sources["baseline"] + sum(sources["factors"]) + sources["group"] + sources["specific"]
    assert total == pytest.approx(last.expected_shortfall)
    assert all(m > 0 for m in sources["factor_mean"])
    groups = view["groups"]
    assert sum(g["contribution"] for g in groups) == pytest.approx(last.expected_shortfall)
    assert sum(g["value"] for g in groups) == pytest.approx(sample.borrower_value.sum())
    for g in groups:
        members = [b for b, group in enumerate(sample.borrower_risk_group) if group == g["id"]]
        assert g["clients"] == len(members)
        assert g["contribution"] == pytest.approx(last.contributions[members].sum())
    assert view["points"]["ids"] == sample.borrower_ids
    assert view["points"]["contribution"] == list(last.contributions)


def test_points_are_limited(monkeypatch):
    monkeypatch.setattr(dashboard, "MAX_POINTS", 20)
    session = finished(cpm.Portfolio.synthetic(num_risk_factors=5, num_risk_groups=30, num_borrowers=60), trials=5_000)
    risk = session.history[-1].contributions
    assert sorted(session.state()["view"]["points"]["contribution"]) == sorted(risk)[-20:]


def test_client_details(sample):
    session = finished(sample, trials=20_000, level=0.99)
    sim = sample.simulate(20_000, chunk_size=CHUNK_SIZE)
    # All 200 trials beyond the value at risk, two per bar
    worst = np.sort(sim.losses)[::-1][:200].reshape(100, 2).mean(axis=1)
    total = np.zeros(len(worst))
    for b, name in enumerate(sample.borrower_ids):
        c = session.state(client=name)["view"]["client"]
        assert (c["id"], c["risk_group"], c["value"]) == (name, sample.borrower_risk_group[b], sample.borrower_value[b])
        assert c["baseline"] + sum(f["risk"] for f in c["factors"]) + c["group"] + c["specific"] == pytest.approx(c["contribution"])
        assert sum(r["probability"] * r["loss"] for r in c["ratings"]) == pytest.approx(c["expected_loss"])
        assert c["ratings"][c["rating"]]["loss"] == 0
        # The migrations in the tail explain the contribution
        assert sum(r["tail_probability"] for r in c["ratings"]) == pytest.approx(1)
        assert sum(r["tail_probability"] * r["loss"] for r in c["ratings"]) == pytest.approx(c["contribution"])
        assert c["tail"]["trials"] == 200
        assert c["tail"]["portfolio"] == pytest.approx(worst)
        assert np.mean(c["tail"]["loss"]) == pytest.approx(c["contribution"])
        total += c["tail"]["loss"]
        members = {x for x, g in zip(sample.borrower_ids, sample.borrower_risk_group) if g == c["risk_group"]}
        assert {m["id"] for m in c["members"]} == members - {name}
        correlation = sample.asset_correlation(name)
        order = [i for i in np.argsort(-correlation, kind="stable") if i != b][: dashboard.MAX_RELATED]
        assert [r["id"] for r in c["related"]] == [sample.borrower_ids[i] for i in order]
        assert [r["correlation"] for r in c["related"]] == list(correlation[order])
    np.testing.assert_allclose(total, worst)
    assert session.state(client="nobody")["view"]["client"] is None


def test_few_trials_beyond_the_value_at_risk(sample):
    session = finished(sample, trials=30_000, level=0.999)
    sim = sample.simulate(30_000, chunk_size=CHUNK_SIZE)
    tail = session.state(client="B01")["view"]["client"]["tail"]
    assert (tail["trials"], len(tail["loss"])) == (30, 30)
    np.testing.assert_allclose(tail["loss"], sim.trial_losses(sim.tail_trials(0.999))[:, sample.borrower_ids.index("B01")])
    # An earlier state has its own trials
    early = session.state(1_000, client="B01")["view"]["client"]["tail"]
    assert early["trials"] == 1


def test_risk_group_details(sample):
    session = finished(sample, trials=20_000, level=0.99)
    contributions = session.history[-1].contributions
    everything = session.state()["view"]
    assert everything["group"] is None and everything["groups_found"] == sample.num_risk_groups
    assert [g["id"] for g in session.state(group_search="?g_b")["view"]["groups"]] == ["RG_B"]
    assert session.state(group_search="nothing")["view"]["groups"] == []
    total = np.zeros(dashboard.TAIL_PARTS)
    for position, row in enumerate(everything["groups"], 1):
        g = session.state(group=row["id"])["view"]["group"]
        assert {k: g[k] for k in row} == row and g["position"] == position
        members = [b for b, name in enumerate(sample.borrower_risk_group) if name == g["id"]]
        assert {c["id"] for c in g["members"]} == {sample.borrower_ids[b] for b in members}
        assert g["clients"] == len(g["members"])
        risks = [c["contribution"] for c in g["members"]]
        assert risks == sorted(contributions[members], reverse=True)
        for name in ("contribution", "expected_loss", "value"):
            assert sum(c[name] for c in g["members"]) == pytest.approx(g[name])
        sources = g["sources"]
        assert sources["baseline"] + sum(f["risk"] for f in sources["factors"]) + sources["group"] + sources["specific"] == pytest.approx(g["contribution"])
        assert (sources["group"] == 0) == (len(members) == 1 or sample.borrower(sample.borrower_ids[members[0]]).eps == 0)
        weights = [sample.borrower(sample.borrower_ids[b]).risk_factors for b in members]
        assert [f["factor"] for f in sources["factors"]] == sorted(set().union(*weights))
        correlation = dict(zip(sample.risk_group_ids, sample.risk_group_correlation(g["id"])))
        assert correlation.pop(g["id"]) == 1
        assert {r["id"]: r["correlation"] for r in g["related"]} == correlation
        assert [r["correlation"] for r in g["related"]] == sorted(correlation.values(), reverse=True)
        total += g["tail"]["loss"]
    np.testing.assert_allclose(total, g["tail"]["portfolio"])
    assert session.state(group="nothing")["view"]["group"] is None


@pytest.mark.parametrize("importance_sampling", [False, True])
def test_tail_levels(sample, importance_sampling):
    session = finished(sample, trials=20_000, level=0.98, importance_sampling=importance_sampling)
    sim, view = session._sim, session.state()["view"]
    assert [m["level"] for m in view["measures"]] == [0.95, 0.98, 0.99, 0.995, 0.999, 0.9997]
    for m in view["measures"]:
        assert (m["var"], m["es"]) == (sim.value_at_risk(m["level"]), sim.expected_shortfall(m["level"]))
    # Levels without a trial beyond them are left out at first
    assert [m["level"] for m in session.state(1_000)["view"]["measures"]] == [0.95, 0.98, 0.99, 0.995, 0.999]
    assert sum(view["tail"]["mass"]) == pytest.approx(0.05, abs=0.03)
    assert view["tail"]["edges"][0] <= view["measures"][0]["var"] and view["tail"]["edges"][-1] >= sim.losses.max()


@pytest.mark.parametrize("importance_sampling", [False, True])
def test_scenario(sample, importance_sampling):
    session = finished(sample, trials=40_000, level=0.99, importance_sampling=importance_sampling)
    assert session.state()["scenario"] is None
    session.compare(Scenario(clients={"B01": 0, "B02": 0.5}, factor=1, shock=2, downgrade=1))
    session.join()
    assert (session.status, session.error) == ("done", "")
    result = session.state()["scenario"]
    # Factor 1 moves by 2, the others by twice their correlation with it
    changed = sample.scenario(scale={"B01": 0, "B02": 0.5}, factor_shift=2 * sample.correlation[1], downgrade=1)
    sim = changed.simulate(40_000, chunk_size=CHUNK_SIZE, shift=session._shift)
    assert result["after"]["es"] == sim.expected_shortfall(0.99)
    assert result["after"]["expected_loss"] == changed.expected_loss
    assert result["before"]["var"] == session.history[-1].value_at_risk
    assert all(e > 0 for e in result["errors"].values())
    # The simulation can go on, a new one forgets the scenario
    session.resume(50_000)
    session.join()
    assert session.state()["scenario"]["trials"] == 40_000
    with pytest.raises(ValueError, match="there is no risk factor 7"):
        session.compare(Scenario(factor=7, shock=1))
    session.start(Settings(trials=20_000_000))
    with pytest.raises(ValueError, match="wait for the end"):
        session.compare(Scenario(shock=1))
    while not session.history:
        pass
    session.pause()
    assert session.state()["scenario"] is None
    # Also possible for a paused simulation, and can be stopped itself
    session.compare(Scenario(shock=1))
    session.pause()
    assert session.status == "paused"


def test_factor_shift():
    correlation = np.array([[4.0, 1.0], [1.0, 1.0]])
    np.testing.assert_allclose(Scenario(shock=2).factor_shift(correlation), [4, 2])
    np.testing.assert_allclose(Scenario(factor=0, shock=2).factor_shift(correlation), [4, 1])
    np.testing.assert_allclose(Scenario(factor=0, shock=2, correlated=False).factor_shift(correlation), [4, 0])


@pytest.mark.parametrize(
    "scenario",
    [{}, {"clients": {"B01": 1}}, {"clients": {"B01": -1}}, {"clients": []}, {"shock": 11}, {"shock": float("nan")},
     {"factor": -1, "shock": 1}, {"factor": "1", "shock": 1}, {"downgrade": -1}, {"downgrade": 0.5}],
)
def test_invalid_scenario(scenario):
    with pytest.raises(ValueError):
        Scenario(**scenario)


@pytest.mark.parametrize("importance_sampling", [False, True])
def test_errors_of_changes_match_the_spread_over_seeds(importance_sampling):
    pf = cpm.Portfolio.synthetic(num_risk_factors=5, num_risk_groups=50, num_borrowers=100)
    changed = Scenario(factor=0, shock=1, downgrade=1).apply(pf)
    shift = pf.calibrate_shift(0.99, pilot_trials=20_000) if importance_sampling else None
    changes, errors = [], []
    for seed in range(80):
        a, b = (p.simulate(20_000, chunk_size=CHUNK_SIZE, seed=seed, shift=shift) for p in (pf, changed))
        changes.append([b.std_dev - a.std_dev, b.value_at_risk(0.99) - a.value_at_risk(0.99), b.expected_shortfall(0.99) - a.expected_shortfall(0.99)])
        errors.append(list(change_errors(a, b, 0.99).values()))
    np.testing.assert_allclose(np.mean(errors, axis=0), np.std(changes, axis=0), rtol=0.3)
    assert set(change_errors(a, b, 0.9999).values()) == {None}


def test_csv(sample):
    session = Session()
    session.load(sample)
    with pytest.raises(ValueError, match="no results"):
        session.clients_csv()
    session = finished(sample, trials=5_000, level=0.99)
    rows = list(csv.DictReader(io.StringIO(session.clients_csv(rank="value"))))
    assert len(rows) == sample.num_borrowers
    assert [float(r["current_value"]) for r in rows] == sorted(sample.borrower_value, reverse=True)
    assert sum(float(r["es_share"]) for r in rows) == pytest.approx(1)
    assert [r["borrower_id"] for r in csv.DictReader(io.StringIO(session.clients_csv(search="b?1")))] != []


def test_search_covers_all_clients():
    session = finished(cpm.Portfolio.synthetic(num_risk_factors=5, num_risk_groups=100, num_borrowers=300), trials=2_000)
    everything = session.state()["view"]
    assert (len(everything["clients"]), everything["found"]) == (dashboard.TOP_CLIENTS, 300)
    view = session.state(search="*")["view"]
    assert (len(view["clients"]), view["found"]) == (dashboard.MAX_FOUND, 300)
    for b in session.portfolio.borrower_ids[::50]:
        assert [c["id"] for c in session.state(search=b)["view"]["clients"]] == [b]


@pytest.mark.parametrize(
    ("search", "found"),
    [
        ("acme", ["ACME AG", "Old Acme"]),
        ("acme*", ["ACME AG"]),
        ("*acme", ["Old Acme"]),
        ("*a*e*", ["ACME AG", "Old Acme"]),
        ("B?", ["B1"]),
        (" b1 ", ["B1", "B12"]),
        ("**", ["ACME AG", "Old Acme", "B1", "B12", "C[1].x"]),
        ("[1].", ["C[1].x"]),
        (".", ["C[1].x"]),
        ("[A-Z]*", []),
    ],
)
def test_client_filter(search, found):
    ids = ["ACME AG", "Old Acme", "B1", "B12", "C[1].x"]
    pattern = dashboard.client_filter(search)
    assert [i for i in ids if pattern.match(i)] == found


def test_empty_search():
    assert dashboard.client_filter("  ") is None


@pytest.mark.parametrize("importance_sampling", [False, True])
def test_errors_match_the_spread_over_seeds(importance_sampling):
    pf = cpm.Portfolio.synthetic(num_risk_factors=5, num_risk_groups=50, num_borrowers=100)
    shift = pf.calibrate_shift(0.99, pilot_trials=20_000) if importance_sampling else None
    sims = [pf.simulate(10_000, seed=seed, shift=shift) for seed in range(200)]
    snapshots = [dashboard.Snapshot.of(sim, 0.99, 0.0, np.zeros(100)) for sim in sims]
    for value, error in (("mean", "mean_error"), ("expected_shortfall", "expected_shortfall_error")):
        spread = np.std([getattr(s, value) for s in snapshots])
        assert np.mean([getattr(s, error) for s in snapshots]) == pytest.approx(spread, rel=0.2)
    exact = np.mean([s.value_at_risk for s in snapshots])
    covered = np.mean([s.value_at_risk_interval[0] <= exact <= s.value_at_risk_interval[1] for s in snapshots])
    assert 0.9 <= covered <= 0.99


def test_pause_and_resume():
    pf = cpm.Portfolio.synthetic(num_risk_factors=5, num_risk_groups=100, num_borrowers=200)
    session = Session()
    with pytest.raises(ValueError, match="load a portfolio"):
        session.start(Settings())
    session.load(pf)
    with pytest.raises(ValueError, match="no simulation"):
        session.resume(1_000)
    session.start(Settings(trials=20_000_000))
    while len(session.history) < 3:
        pass
    session.pause()
    assert session.status == "paused"
    n = session.history[-1].trials
    assert n < 20_000_000
    with pytest.raises(ValueError, match="already simulated"):
        session.resume(n - CHUNK_SIZE)
    for trials in (n + 5_000, n + 7_000):
        session.resume(trials)
        session.join()
        assert session.status == "done"
        sim = pf.simulate(trials, chunk_size=CHUNK_SIZE)
        assert session.history[-1].expected_shortfall == sim.expected_shortfall(0.999)
        np.testing.assert_allclose(session.history[-1].contributions, sim.es_contributions(0.999).values, rtol=1e-9)


def test_batch_size():
    size = dashboard.batch_size
    assert size(0, 1e6, 0.0) == CHUNK_SIZE
    # Fast updates: 10% more trials, or as many as possible in the time between two updates
    assert size(100_000, 1e6, 0.002) == 10_000
    assert size(10_000_000, 1e6, 0.01) == 400_000
    # Slow updates: the simulation takes a multiple of their time, but at most 25% more trials
    assert size(10_000_000, 1e6, 0.5) == 2_000_000
    assert size(10_000_000, 1e6, 5.0) == 2_500_000
    # Slow simulation
    assert size(100_000, 100.0, 0.01) == CHUNK_SIZE


def test_slow_updates_do_not_shrink_the_batches(sample, monkeypatch):
    # An update takes longer than BATCH_SECONDS, like with very many trials
    monkeypatch.setattr(dashboard, "BATCH_SECONDS", 0.005)
    snapshot = dashboard.Snapshot.of

    def slow(*args):
        time.sleep(0.02)
        return snapshot(*args)

    monkeypatch.setattr(dashboard.Snapshot, "of", slow)
    trials = [s.trials for s in finished(sample, trials=400_000).history]
    assert len(trials) < 60
    assert min(np.diff(trials)[-10:-1]) > 10 * CHUNK_SIZE


def test_history_is_thinned_out(sample, monkeypatch):
    monkeypatch.setattr(dashboard, "MAX_SNAPSHOTS", 10)
    session = finished(sample, trials=200_000)
    trials = [s.trials for s in session.history]
    assert len(trials) <= 10
    assert trials == sorted(set(trials))
    assert trials[0] == CHUNK_SIZE and trials[-1] == 200_000


def test_portfolio_without_risk():
    pf = cpm.Portfolio(
        [[1.0]],
        [
            cpm.Borrower(
                id="A", risk_group="G", rating=0, r2=0.3, eps=0.2,
                transition_probabilities=[0.9, 0.1], risk_factors=[1.0], valuations=[1.0, 1.0],
            )
        ],
    )
    view = finished(pf, trials=5_000).state()["view"]
    assert view["histogram"]["mass"] == [1.0]


@pytest.mark.parametrize(
    "settings",
    [{"trials": 0}, {"trials": 10**9}, {"trials": 1.5}, {"level": 1.0}, {"level": float("nan")}, {"seed": -1}, {"seed": "1"}],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError, match=next(iter(settings))):
        Settings(**settings)


@pytest.fixture
def server():
    with dashboard.make_server(Session(), port=0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        yield server
        server.shutdown()
        thread.join()


def request(server, path, data=None, **headers):
    body = None if data is None else json.dumps(data).encode()
    headers = {"Content-Type": "application/json"} | {k.replace("_", "-"): v for k, v in headers.items()}
    req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}", body, headers)
    try:
        with urllib.request.urlopen(req) as answer:
            return answer.status, answer.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server(server):
    status, page = request(server, "/")
    assert status == 200 and b"<title>" in page
    assert json.loads(request(server, "/api/state")[1])["portfolio"] is None

    assert request(server, "/api/load", {"files": CONTENTS, "name": "Sample"})[0] == 200
    settings = {"trials": 3_000, "level": 0.99, "seed": 1, "importance_sampling": False}
    assert request(server, "/api/start", settings)[0] == 200
    server.session.join()
    state = json.loads(request(server, "/api/state?rank=value&trials=1000")[1])
    assert (state["status"], state["portfolio"]["name"], state["view"]["trials"]) == ("done", "Sample", 1_000)
    assert state["settings"] == settings
    status, table = request(server, "/api/clients.csv?search=B01")
    assert status == 200 and table.decode().splitlines()[1].startswith("B01,RG_A,")
    assert request(server, "/api/scenario", {"clients": {"B01": 0}})[0] == 200
    server.session.join()
    state = json.loads(request(server, "/api/state?client=B01")[1])
    assert state["scenario"]["changes"]["clients"] == {"B01": 0} and state["view"]["client"]["id"] == "B01"
    view = json.loads(request(server, "/api/state?group=RG_A&group_search=rg_b")[1])["view"]
    assert view["group"]["id"] == "RG_A" and [g["id"] for g in view["groups"]] == ["RG_B"]
    assert request(server, "/api/scenario", {"clients": {"X": 0}})[0] == 400
    assert request(server, "/api/resume", {"trials": 5_000})[0] == 200
    server.session.join()
    assert json.loads(request(server, "/api/state")[1])["view"]["trials"] == 5_000


def test_server_refuses_invalid_requests(server):
    def error(*args, **kwargs):
        status, body = request(server, *args, **kwargs)
        return status, json.loads(body)["error"]

    assert error("/api/load", {"files": {"borrower.csv": ""}})[1].startswith("missing files: correlation_matrix.csv")
    broken = CONTENTS | {"borrower.csv": "borrower_id\nB01\n"}
    status, message = error("/api/load", {"files": broken})
    assert status == 400 and "borrower.csv" in message and "/tmp" not in message
    assert error("/api/start", {"trials": 1_000})[1] == "load a portfolio first"
    assert error("/api/start", {"unknown": 1})[0] == 400
    assert error("/api/state?rank=value&trials=x")[0] == 400
    assert error("/other")[0] == 404
    # Requests of other web pages
    assert error("/api/pause", {}, Content_Type="text/plain")[0] == 400
    assert error("/api/state", Host="example.com")[0] == 403
