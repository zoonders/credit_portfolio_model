# Credit Portfolio Model for Python

Python bindings of the Rust crate
[credit_portfolio_model](https://github.com/zoonders/credit_portfolio_model): correlated rating migrations of a
credit portfolio, its loss distribution, value at risk, expected shortfall, contributions per borrower, scenarios and
importance sampling. The model and the input data are described in the README of the crate.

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

# VaR of the portfolio minus VaR of the portfolio without the borrower, for every borrower
dict(zip(sim.borrower_ids, sim.incremental_value_at_risk(0.99)))

# What the risk factors add to the expected shortfall, one row per borrower and one column per factor
by_factor, baseline, factor_mean = sim.factor_contributions(0.99)
# What the common risk driver of its risk group adds per borrower. The rest is due to the borrower alone
by_group = sim.risk_group_contributions(0.99)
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

A scenario resizes borrowers or puts the portfolio under stress. With the same seed, trials and chunk size it uses the
same random numbers, so the difference of the results is the effect of the scenario:

```python
stressed = pf.scenario(
    scale={"A": 0.5},               # half of the valuations, 0 removes the borrower
    factor_shift=[1.0, 0.0],        # added to the risk factors, positive values are adverse (with positive weights)
    downgrade=1,                    # all borrowers one rating class worse
)
stressed.simulate(1_000_000).expected_shortfall(0.999) - pf.simulate(1_000_000).expected_shortfall(0.999)
```

A simulation can be continued, with the same result as simulating all trials at once:

```python
sim = pf.simulate(100_000)
sim = sim.extend(400_000)       # 500,000 trials in total
```

## Dashboard
The dashboard shows the loss distribution, the risk measures and where the risk comes from in the browser, while the
simulation is running:

```sh
uv run cpm-dashboard ../data/sample                 # simulates the portfolio right away
uv run cpm-dashboard                                # load the csv files on the page, or a random demo portfolio
uv run cpm-dashboard ../data/sample --trials 5000000 --level 0.99 --importance-sampling
```

or from Python, which also works for a portfolio built in Python:

```python
from credit_portfolio_model import dashboard

dashboard.serve(pf, dashboard.Settings(trials=5_000_000, level=0.99))   # runs until Ctrl-C
```

* The simulation runs in batches. After every batch the page updates and adds a point to the charts of the results by
  number of trials, with their 95% confidence intervals. An update takes longer the more trials there are, so the page
  updates less often then, to spend most of the time on the simulation. The slider goes back to the results after fewer trials
* The loss distribution has a logarithmic vertical axis, so that the tail is visible. Untick "Logarithmic" for a linear one,
  and choose "Only the tail" to zoom into the losses beyond the 95% value at risk. A table below
  the chart, closed at first, lists value at risk and expected shortfall at several levels
* "Where the risk comes from" is a waterfall from zero to the expected shortfall: a baseline (the expected loss with all
  risk factors at their average), what the factors add in the worst trials, what the risk groups add, and a rest due to
  single clients. Clients and risk groups have the same waterfall in their details. In every trial of the tail, the
  expected loss of a client given the factors is compared with the baseline, and the difference is split between its
  factors in proportion to weight times factor. A factor that moved against the loss gets a negative part. The part of
  the risk group is the further change if the common risk driver of the group is known, too. It is zero for the only
  client of a group. The 8 factors with the largest parts are shown, the others are summed up
* "Risk by risk group" sums up the contributions of the clients of a group, whatever they come from. The search looks
  through all groups, like the one of the clients below
* Click a risk group to see all of its clients, its total risk contribution, expected loss and value, where its risk comes
  from, its losses beyond the value at risk and its correlation with the other groups. This is the correlation of the asset
  values of the groups, the sums over their clients weighted with the current value (`Portfolio.risk_group_correlation`).
  It follows from `r2`, `eps` and the risk factors without simulation. The incremental VaR of clients does not add up to
  the one of the group: "What if it is removed" simulates the portfolio without the whole group
* The top clients are ranked by their contribution to the expected shortfall, or by incremental VaR, expected loss or
  current value. The search looks through all clients: `*` stands for any characters and `?` for a single one, without
  them it finds all ids that contain the text. "Download csv" saves all clients, or those that match the search
* The range of the incremental VaR is its 95% confidence interval. It is an approximation, which can be too narrow for
  clients that make up much of the risk
* Click a client to see its rating, factors, possible losses and its losses beyond the value at risk. Its migration
  probabilities are shown over all trials and in the tail, the trials behind the expected shortfall. The latter times the
  loss in every rating add up to its risk contribution. Below are links to the other clients of its risk group and to
  those with the highest correlation of the asset values, which follows from `r2`, `eps`, the risk factors and the risk
  groups without simulation
* The losses of a client or risk group beyond the value at risk cover all trials beyond the chosen confidence level,
  sorted by the loss of the portfolio. With more than 100 of them, every bar is the average of several trials
* "Risk against size" compares the risk contribution of the clients with their current value. The dashed line is the
  average of the portfolio, the marked clients exceed it by the largest amounts
* "What if" simulates the same trials with removed or resized clients or under stress, and compares the results:
    * A shock moves the mean of a risk factor by a number of standard deviations, positive values are adverse. Its
      randomness stays. "Correlated factors move along" moves the others by what their correlation with it suggests
    * With worse ratings, all clients get the average transition probabilities of the clients now in the worse class, at
      most the last one before default. Losses are relative to today's value
    * The error of a change comes from 20 parts of the trials. It is left out with less than 5 trials beyond the VaR
      in each of them
* "Save report" saves the page as a single html file, which needs neither the server nor internet access
* While the simulation runs, the contributions are estimates, and the incremental VaR, the sources of the risk and the losses
  beyond the value at risk are updated only now and then. All of them are updated after the last trial. This needs extra simulations of the same trials, so a run takes four to
  five times as long as `simulate` alone
* The results are those of `simulate` with the same seed and `chunk_size=1_000`
* A simulation can be paused, and continued with more trials
* The page is served by Python itself, without further packages or internet access, and only to this computer.
  There is no login, so think twice before using `--host` to open it to the network

## Good to know

* Results per borrower are in the order of `borrower_ids`: sorted by risk group, not in the order of the input
* The same input, seed, number of trials and chunk size give the same losses as the command line tool
* Invalid input raises a `ValueError` that names the borrower
* The arrays of a simulation are read-only views without a copy, use `.copy()` to modify them
* The simulation uses all cores and releases the GIL. The environment variable `RAYON_NUM_THREADS` limits the number
  of threads. A running simulation cannot be interrupted with Ctrl-C before it is finished, except by simulating in
  steps with `extend` (`incremental_value_at_risk` can always be interrupted); `progress=True` shows a progress bar in the terminal
