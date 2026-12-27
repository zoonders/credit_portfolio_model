import csv
import itertools
import math
import shutil
import subprocess
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import credit_portfolio_model as cpm

ROOT = Path(__file__).parents[2]
SAMPLE = ROOT / "data" / "sample"


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sample_input():
    """Correlation matrix and borrowers of the sample csv files"""
    cells = rows(SAMPLE / "correlation_matrix.csv")
    n = 1 + max(int(c["risk_factor_1"]) for c in cells)
    correlation = np.zeros((n, n))
    for c in cells:
        correlation[int(c["risk_factor_1"]), int(c["risk_factor_2"])] = float(c["correlation"])

    factors, transitions = defaultdict(dict), defaultdict(dict)
    for r in rows(SAMPLE / "risk_factors.csv"):
        factors[r["borrower_id"]][int(r["risk_factor"])] = float(r["weight"])
    for r in rows(SAMPLE / "transition_probabilities.csv"):
        transitions[r["borrower_id"]][int(r["rating"])] = float(r["probability"])
    values, exposures = defaultdict(dict), defaultdict(list)
    for r in rows(SAMPLE / "valuations.csv"):
        values[r["exposure_id"]][int(r["rating"])] = float(r["valuation"])
    for r in rows(SAMPLE / "exposures.csv"):
        val = values[r["exposure_id"]]
        exposures[r["borrower_id"]].append([val[k] for k in sorted(val)])
    borrowers = [
        cpm.Borrower(
            id=(b := r["borrower_id"]),
            risk_group=r["risk_group"],
            rating=int(r["rating"]),
            r2=float(r["r2"]),
            eps=float(r["eps"]),
            transition_probabilities=[transitions[b][k] for k in sorted(transitions[b])],
            risk_factors=factors[b],
            valuations=exposures[b],
        )
        for r in rows(SAMPLE / "borrower.csv")
    ]
    return correlation, borrowers


@pytest.fixture(scope="module")
def sample():
    return cpm.Portfolio.from_csv(SAMPLE)


def borrower(**kwargs):
    default = cpm.Borrower(
        id="A",
        risk_group="G",
        rating=0,
        r2=0.3,
        eps=0.2,
        transition_probabilities=[0.9, 0.1],
        risk_factors=[1.0],
        valuations=[100.0, 40.0],
    )
    return replace(default, **kwargs)


def test_from_csv(sample):
    assert (sample.num_borrowers, sample.num_risk_groups, sample.num_risk_factors) == (12, 7, 3)
    assert len(sample.borrower_ids) == 12
    assert sample.expected_loss == pytest.approx(221_430)
    assert sample.borrower_expected_loss.sum() == pytest.approx(221_430)


def test_portfolio_from_python_equals_csv(sample):
    correlation, borrowers = sample_input()
    pf = cpm.Portfolio(correlation, borrowers)
    assert pf.borrower_ids == sample.borrower_ids
    np.testing.assert_array_equal(pf.correlation, correlation)
    np.testing.assert_array_equal(pf.simulate(5_000, seed=7).losses, sample.simulate(5_000, seed=7).losses)

    # Dense weights and numpy arrays are the same input
    arrays = [
        replace(
            b,
            risk_factors=np.array([b.risk_factors.get(k, 0.0) for k in range(len(correlation))]),
            transition_probabilities=np.array(b.transition_probabilities),
            valuations=np.asfortranarray(b.valuations),
        )
        for b in borrowers
    ]
    pf = cpm.Portfolio(correlation.tolist(), arrays)
    np.testing.assert_array_equal(pf.simulate(5_000, seed=7).losses, sample.simulate(5_000, seed=7).losses)


@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo to run the binary")
@pytest.mark.parametrize("importance_sampling", [False, True])
def test_same_results_as_binary(sample, tmp_path, importance_sampling):
    args = ["--num-trials", "20000", "--chunk-size", "1000", "--seed", "3", "--contribution-level", "0.99"]
    if importance_sampling:
        args += ["--importance-sampling", "--is-pilot-trials", "20000"]
    cargo = ["cargo", "run", "--release", "--quiet", "--manifest-path", ROOT / "Cargo.toml", "--"]
    subprocess.run([*cargo, "--quiet", "--input", SAMPLE, "--output", tmp_path, *args], check=True)

    shift = sample.calibrate_shift(0.99, pilot_trials=20_000, chunk_size=1_000, seed=3) if importance_sampling else None
    sim = sample.simulate(20_000, chunk_size=1_000, seed=3, shift=shift)
    dist = rows(tmp_path / "loss_distribution.csv")
    np.testing.assert_array_equal(sim.losses, [float(r["Loss"]) for r in dist])
    if importance_sampling:
        np.testing.assert_array_equal(sim.weights, [float(r["Weight"]) for r in dist])
    else:
        assert sim.weights is None

    measures = {(r["measure"], r["level"]): float(r["value"]) for r in rows(tmp_path / "risk_measures.csv")}
    assert sim.mean == measures["mean", ""]
    assert sim.std_dev == measures["std_dev", ""]
    if importance_sampling:
        assert sim.total_weight == measures["total_weight", ""]
        assert sim.effective_sample_size == measures["effective_sample_size", ""]
    for q in (0.9, 0.99, 0.999):
        assert sim.value_at_risk(q) == measures["value_at_risk", str(q)]
        assert sim.expected_shortfall(q) == measures["expected_shortfall", str(q)]

    # Sums over the borrowers depend on the order in which the threads finish, up to rounding
    contributions = sim.es_contributions(0.99)
    out = rows(tmp_path / "risk_contributions.csv")
    assert contributions.borrower_ids == [r["borrower_id"] for r in out]
    np.testing.assert_allclose(contributions.values, [float(r["es_contribution"]) for r in out], rtol=1e-9)
    incremental = sim.incremental_value_at_risk(0.99)
    np.testing.assert_allclose(incremental, [float(r["incremental_var"]) for r in out], rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(sim.borrower_expected_loss, [float(r["expected_loss"]) for r in out], rtol=1e-9)


def test_risk_measures_match_numpy(sample):
    sim = sample.simulate(10_000, seed=1)
    losses = np.sort(sim.losses)
    assert sim.num_trials == len(losses) == 10_000
    assert sim.mean == pytest.approx(losses.mean())
    assert sim.std_dev == pytest.approx(losses.std())
    assert sim.value_at_risk(0.99) == losses[9_899]
    assert sim.expected_shortfall(0.99) == pytest.approx(losses[-100:].mean())
    contributions = sim.es_contributions(0.99)
    assert contributions.level == 0.99
    assert contributions.value_at_risk == sim.value_at_risk(0.99)
    assert contributions.expected_shortfall == sim.expected_shortfall(0.99)
    assert contributions.values.sum() == pytest.approx(sim.expected_shortfall(0.99))


def test_incremental_value_at_risk(sample):
    # Agrees with separate simulations of the portfolios without each borrower
    correlation, borrowers = sample_input()
    sim = sample.simulate(400_000, seed=1)
    incremental = dict(zip(sim.borrower_ids, sim.incremental_value_at_risk(0.99)))
    for b in borrowers:
        rest = cpm.Portfolio(correlation, [x for x in borrowers if x is not b])
        expected = sim.value_at_risk(0.99) - rest.simulate(400_000, seed=2).value_at_risk(0.99)
        assert incremental[b.id] == pytest.approx(expected, abs=0.02 * sim.value_at_risk(0.99))

    # Without the only borrower nothing is left
    alone = cpm.Portfolio([[1.0]], [borrower()]).simulate(10_000)
    assert alone.incremental_value_at_risk(0.99) == [alone.value_at_risk(0.99)] == [60.0]


def test_borrower_and_risk_groups(sample):
    _, borrowers = sample_input()
    for b in borrowers:
        copy = sample.borrower(b.id)
        assert (copy.id, copy.risk_group, copy.rating, copy.r2, copy.eps) == (b.id, b.risk_group, b.rating, b.r2, b.eps)
        assert copy.risk_factors == {k: w for k, w in b.risk_factors.items() if w}
        np.testing.assert_array_equal(copy.transition_probabilities, b.transition_probabilities)
        np.testing.assert_array_equal(copy.valuations, b.valuations)
        assert sample.borrower_risk_group[sample.borrower_ids.index(b.id)] == b.risk_group
    # The copies build the same portfolio
    again = cpm.Portfolio(sample.correlation, [sample.borrower(b) for b in sample.borrower_ids])
    np.testing.assert_array_equal(again.simulate(2_000).losses, sample.simulate(2_000).losses)
    assert again.borrower_risk_group == sample.borrower_risk_group
    with pytest.raises(ValueError, match="unknown borrower X"):
        sample.borrower("X")


def test_scenario(sample):
    # Removing a borrower is the same as subtracting its losses
    sim = sample.simulate(5_000, chunk_size=1_000, seed=4)
    first = sample.borrower_ids[0]
    without = sample.scenario(scale={first: 0}).simulate(5_000, chunk_size=1_000, seed=4)
    losses = sim.trial_losses(np.arange(5_000))
    assert losses.shape == (5_000, sample.num_borrowers)
    np.testing.assert_allclose(losses.sum(axis=1), sim.losses, atol=1e-6)
    np.testing.assert_allclose(without.losses, sim.losses - losses[:, 0], atol=1e-6)
    # An adverse shock or a downgrade makes it worse, a shift back undoes a shock
    shocked = sample.scenario(factor_shift=[1.0] * 3)
    assert shocked.expected_loss > sample.expected_loss
    assert shocked.scenario(factor_shift=[-1.0] * 3).expected_loss == pytest.approx(sample.expected_loss)
    assert sample.scenario(downgrade=1).expected_loss > sample.expected_loss
    np.testing.assert_array_equal(shocked.borrower_value, sample.borrower_value)

    for arguments, message in (
        ({"scale": {"X": 1}}, "unknown borrower X"),
        ({"scale": {first: -1}}, "not negative"),
        ({"factor_shift": [1.0]}, "3 risk factors"),
        ({"factor_shift": [float("nan")] * 3}, "finite"),
    ):
        with pytest.raises(ValueError, match=message):
            sample.scenario(**arguments)
    for trial in (-1, 5_000):
        with pytest.raises(ValueError, match="not one of"):
            sim.trial_losses([trial])


def test_factor_contributions(sample):
    sim = sample.simulate(100_000, seed=1)
    split, baseline, mean = sim.factor_contributions(0.99)
    assert (split.shape, baseline.shape, mean.shape) == ((12, 3), (12,), (3,))
    assert (mean > 0).all() and (split.sum(axis=0) > 0).all()
    assert baseline.sum() + split.sum() < sim.expected_shortfall(0.99)
    with pytest.raises(ValueError, match="max_trials"):
        sim.factor_contributions(0.99, max_trials=0)


def test_risk_group_contributions(sample):
    sim = sample.simulate(100_000, seed=1)
    group = sim.risk_group_contributions(0.99)
    split, baseline, _ = sim.factor_contributions(0.99)
    assert group.shape == (12,)
    assert 0 < group.sum() < sim.expected_shortfall(0.99) - baseline.sum() - split.sum()
    with pytest.raises(ValueError, match="max_trials"):
        sim.risk_group_contributions(0.99, max_trials=0)


def test_incremental_value_at_risk_can_be_stopped():
    sim = cpm.Portfolio.synthetic().simulate(300_000)
    shares = []

    def callback(share):
        shares.append(share)
        if len(shares) == 3:
            raise InterruptedError("enough")

    with pytest.raises(InterruptedError, match="enough"):
        sim.incremental_value_at_risk(0.99, callback=callback)
    assert len(shares) == 3 and 0 <= shares[0] <= shares[2] < 1


def test_importance_sampling_agrees_with_plain_monte_carlo():
    pf = cpm.Portfolio.synthetic(num_risk_factors=5, num_risk_groups=50, num_borrowers=100)
    shift = pf.calibrate_shift(0.99, pilot_trials=20_000)
    assert shift.mu.shape == (5,)
    sim = pf.simulate(50_000, shift=shift)
    assert sim.total_weight == pytest.approx(1, abs=0.05)
    assert sim.expected_shortfall(0.99) == pytest.approx(pf.simulate(200_000).expected_shortfall(0.99), rel=0.05)
    # A shift can be stored and built again
    again = cpm.MeanShift(shift.mu, defensive=shift.defensive)
    np.testing.assert_array_equal(pf.simulate(1_000, shift=again).losses, pf.simulate(1_000, shift=shift).losses)


def test_arrays_are_read_only_and_outlive_the_simulation(sample):
    losses = sample.simulate(1_000, seed=5).losses
    np.testing.assert_array_equal(losses, sample.simulate(1_000, seed=5).losses)
    with pytest.raises(ValueError):
        losses[0] = 1.0
    with pytest.raises(ValueError):
        losses.flags.writeable = True


def test_probabilities_rounded_above_one():
    p = [0.2, 0.4, 0.3, 0.1, 0.0]
    assert list(itertools.accumulate(p))[-1] > 1
    pf = cpm.Portfolio([[1.0]], [borrower(transition_probabilities=p, valuations=[1, 1, 1, 1, 0])])
    assert pf.simulate(1_000).losses.max() == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"rating": 2}, "rating 2"),
        ({"r2": 1.1}, "r2"),
        ({"eps": -0.1}, "eps"),
        ({"eps": math.nan}, "eps"),
        ({"transition_probabilities": [0.9, 0.2]}, "sum to 1"),
        ({"transition_probabilities": [1.1, -0.1]}, "non-negative"),
        ({"transition_probabilities": []}, "sum to 1"),
        ({"risk_factors": [1.0, 1.0]}, "2 risk factor weights"),
        ({"risk_factors": {1: 1.0}}, "risk factor 1"),
        ({"risk_factors": {}}, "at least one weight"),
        ({"valuations": [1.0, 1.0, 1.0]}, "valuations"),
        ({"valuations": []}, "valuations"),
        ({"valuations": [1.0, math.inf]}, "finite"),
    ],
)
def test_invalid_borrower(change, message):
    with pytest.raises(ValueError, match=f"borrower A: .*{message}"):
        cpm.Portfolio([[1.0]], [borrower(**change)])


def test_invalid_portfolio():
    with pytest.raises(ValueError, match="duplicate"):
        cpm.Portfolio([[1.0]], [borrower(), borrower()])
    with pytest.raises(ValueError, match="empty"):
        cpm.Portfolio([[1.0]], [])
    with pytest.raises(ValueError, match="positive definite"):
        cpm.Portfolio([[1.0, 2.0], [2.0, 1.0]], [borrower()])
    with pytest.raises(ValueError, match="symmetric"):
        cpm.Portfolio([[1.0, 0.5], [0.4, 1.0]], [borrower()])
    with pytest.raises(ValueError, match="square"):
        cpm.Portfolio([[1.0, 0.5]], [borrower()])


def test_invalid_csv(tmp_path):
    with pytest.raises(FileNotFoundError, match="correlation_matrix.csv"):
        cpm.Portfolio.from_csv(tmp_path)
    shutil.copytree(SAMPLE, tmp_path, dirs_exist_ok=True)
    (tmp_path / "correlation_matrix.csv").write_text(
        "risk_factor_1,risk_factor_2,correlation\n0,0,1\n0,1,2\n1,0,2\n1,1,1\n2,2,1\n"
    )
    with pytest.raises(ValueError, match="NotPositiveDefinite"):
        cpm.Portfolio.from_csv(tmp_path)


def test_invalid_simulation(sample):
    with pytest.raises(ValueError, match="num_trials"):
        sample.simulate(0)
    with pytest.raises(ValueError, match="chunk_size"):
        sample.simulate(10, chunk_size=0)
    with pytest.raises(ValueError, match="3 risk factors"):
        sample.simulate(10, shift=cpm.MeanShift([1.0]))
    with pytest.raises(ValueError, match="defensive"):
        cpm.MeanShift([1.0], defensive=1.0)
    with pytest.raises(ValueError, match="overflow"):
        sample.simulate(100, shift=cpm.MeanShift([1e200] * 3))
    with pytest.raises(ValueError, match="level"):
        sample.calibrate_shift(99.9)
    sim = sample.simulate(10)
    for f in (sim.value_at_risk, sim.expected_shortfall, sim.es_contributions, sim.incremental_value_at_risk):
        with pytest.raises(ValueError, match="level"):
            f(1.0)


def test_risk_group_correlation(sample):
    assert sample.risk_group_ids == sorted(set(sample.borrower_risk_group))
    matrix = np.array([sample.risk_group_correlation(g) for g in sample.risk_group_ids])
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    np.testing.assert_array_equal(np.diag(matrix), 1)
    # Groups of one borrower have the correlation of the borrowers
    clients = {g: sample.borrower_ids[sample.borrower_risk_group.index(g)] for g in ("RG_B", "RG_D")}
    a, b = clients.values()
    expected = sample.asset_correlation(a)[sample.borrower_ids.index(b)]
    assert matrix[sample.risk_group_ids.index("RG_B"), sample.risk_group_ids.index("RG_D")] == pytest.approx(expected)
    with pytest.raises(ValueError, match="unknown risk group X"):
        sample.risk_group_correlation("X")
