# Credit Portfolio Model for Python

Python bindings of the Rust crate
[credit_portfolio_model](https://github.com/zoonders/credit_portfolio_model): correlated rating migrations of a
credit portfolio, its loss distribution, value at risk, expected shortfall, contributions per borrower and importance
sampling. The model and the input data are described in the README of the crate.

## Installation
The package is managed with [uv](https://docs.astral.sh/uv/). Building it needs a
[Rust toolchain](https://rustup.rs) (1.88 or later); uv takes care of everything else, including the build tool
[maturin](https://www.maturin.rs).

```sh
cd python
uv sync           # builds the extension (optimized) into .venv
uv run pytest     # runs the tests
uv run python     # Python with the package installed
```

`uv sync` and `uv run` rebuild the extension whenever the Rust code of the bindings or of the crate changed.

To use it in another uv project, add it from git or from a local checkout:

```sh
uv add "git+https://github.com/zoonders/credit_portfolio_model#subdirectory=python"
uv add /path/to/credit_portfolio_model/python
```

`uv build` writes a wheel to `python/dist`, which runs on all Python versions from 3.11 on.

## Usage
Read the portfolio from the same six csv files as the command line tool and simulate it:

```python
import credit_portfolio_model as cpm

pf = cpm.Portfolio.from_csv("../data/sample")
sim = pf.simulate(1_000_000, seed=42)

sim.losses                      # numpy array with the loss of every trial
sim.mean, pf.expected_loss      # simulated and analytical expected loss
sim.value_at_risk(0.999)
sim.expected_shortfall(0.999)

contributions = sim.es_contributions(0.99)
dict(zip(contributions.borrower_ids, contributions.values))
```

Or build it in Python:

```python
correlation = [[1.0, 0.5], [0.5, 1.0]]
borrowers = [
    cpm.Borrower(
        id="A",
        risk_group="Group 1",
        rating=0,
        r2=0.2,
        eps=0.3,
        transition_probabilities=[0.95, 0.04, 0.01],
        risk_factors={0: 0.7, 1: 0.3},          # or one weight per factor: [0.7, 0.3]
        valuations=[[100.0, 97.0, 45.0],        # one row per exposure, one column per rating class
                    [50.0, 49.0, 20.0]],
    ),
    cpm.Borrower(
        id="B",
        risk_group="Group 1",
        rating=1,
        r2=0.4,
        eps=0.3,
        transition_probabilities=[0.05, 0.9, 0.05],
        risk_factors={1: 1.0},
        valuations=[200.0, 195.0, 80.0],        # a single exposure
    ),
]
pf = cpm.Portfolio(correlation, borrowers)
```

Importance sampling gives more accurate tail measures with the same number of trials:

```python
shift = pf.calibrate_shift(level=0.999)
sim = pf.simulate(1_000_000, shift=shift)
sim.expected_shortfall(0.999)   # all risk measures take the likelihood ratios `sim.weights` into account
```

Good to know:

* Results per borrower are in the order of `borrower_ids`: sorted by risk group, not in the order of the input
* The same input, seed, number of trials and chunk size give the same losses as the command line tool
* Invalid input raises a `ValueError` that names the borrower
* The arrays of a simulation are read-only views without a copy, use `.copy()` to modify them
* The simulation uses all cores and releases the GIL. The environment variable `RAYON_NUM_THREADS` limits the number
  of threads. A running simulation cannot be interrupted with Ctrl-C before it is finished; `progress=True` shows a
  progress bar in the terminal
