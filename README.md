# Credit Portfolio Model
A rust implementaiton of a credit portfolio model. 

[![Crates.io](https://img.shields.io/crates/v/credit_portfolio_model)](https://crates.io/crates/credit_portfolio_model)
[![Docs.rs](https://docs.rs/credit_portfolio_model/badge.svg)](https://docs.rs/credit_portfolio_model)
[![Build Status](https://img.shields.io/github/actions/workflow/status/zoonders/credit_portfolio_model/rust.yml)](https://github.com/zoonders/credit_portfolio_model/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Features
This is an early implementation of a credit portfolio model that simulates correlated rating migrations in a portfolio. The
correlation structure is based on a Merton-type factor model. Rating migrations are based on the asset value $z$ exceeding
a certain threshold.
```math
z>c
```
The random variable `z` is standard normally distributed. Hence, the thresholds are calculated from pre-defined migration or default probabilities
using the cumulative normal distribution. The asset value $z$ itself is a linear combination of multiple standard normal random variables
```math
z=\sqrt{r^2}\cdot y+\sqrt{1-r^2}\cdot\left(\sqrt{1-\epsilon}\cdot e_1 + \sqrt{\epsilon}\cdot e_2\right)
```
Here, the variables are defined as follows:
* $`e_1`$ is the idiosyncratic risk variable only corresponding to the borrower
* $`e_2`$ is the idiosyncratic risk variable of the risk group that the borrower belongs to, e.g. linked to other companies through ownership
* $`y`$ is the systematic risk, which is defined as a linear combination of the vector $`x`$ which is distributed according to a multivariate
normal distribution with covariance matrix $`\Sigma`$. Besides, the borrower dependency to the risk drives is specified by weights $`\phi`$.
The resulting random variable is then defined as $`y=\frac{\phi\cdot x}{\sqrt{\phi^T\cdot\Sigma\cdot\phi}}`$.
* $`r^2`$ and $\epsilon$ specifiy the correlation of the borrowers asset value to the systematic component or the risk group.

The following features are implemented:
* Migration mode
* Risk groups
* Multi-threading
* Value at risk and expected shortfall at any confidence level
* Expected shortfall contributions per borrower (Euler allocation)
* Incremental value at risk per borrower
* Importance sampling of the systematic factors for more accurate tail measures
* Python bindings, see [python/README.md](python/README.md)

Features that could be implemented, but are not at the moment
* Random losses based on random process in case of default

## Installation
Install the package via

```sh
cargo install credit_portfolio_model
```

## Usage
The crate comes with a binary that reads csv-data with the portfolio information and outputs the loss-distribution
and its risk measures.

```sh
credit_portfolio_model --input /path/to/read/input/csv/files/from --output /path/to/store/output/csv --num-trials NUMBERTRIALS --chunk-size TRIALSPERTHREAD --seed SEED
```

Options for the tail of the loss distribution:

* `--levels 0.9,0.99,0.999` - confidence levels of value at risk and expected shortfall (default as shown)
* `--contribution-level Q` - write the expected shortfall contributions and the incremental value at risk of all borrowers
  at level `Q` to `risk_contributions.csv`. This simulates the trials two more times with the same random numbers, so it
  roughly triples the run time
* `--importance-sampling` - shift the systematic factors towards the tail, see below. `--is-level` (default: the
  contribution level or the highest of `--levels`), `--is-pilot-trials` (default 100,000), `--is-iterations`
  (default 4) and `--is-defensive` (default 0.1) control the calibration

Terminal output:

* While running, progress bars on stderr show the trials done, throughput, elapsed time and ETA of every phase
  (importance sampling calibration, simulation, contributions, incremental VaR). They are drawn only if stderr is a terminal; `-q` /
  `--quiet` turns them and the status messages off. The counter is updated once per batch of trials, so it does not
  slow down the simulation measurably.
* At the end a result overview is printed on stdout: run statistics (trials/s, times, effective sample size with
  importance sampling), analytical and simulated expected loss with its standard error, standard deviation (unexpected
  loss), median, minimum and maximum, VaR, ES and VaR - EL per level, a histogram of the loss distribution with the
  VaR levels marked and, with `--contribution-level`, the `--top N` (default 10) borrowers by ES contribution.

Output files:

* `loss_distribution.csv` - portfolio loss of every trial (`Loss`), with importance sampling also its likelihood ratio
  (`Weight`)
* `risk_measures.csv` - `measure,level,value` rows: analytical `expected_loss`, simulated `mean` and `std_dev`,
  `median`, `value_at_risk` and `expected_shortfall` per level; with importance sampling also `total_weight` (close to
  1) and `effective_sample_size`
* `risk_contributions.csv` - `borrower_id`, simulated `expected_loss`, `es_contribution`, `es_share` and
  `incremental_var` per borrower (with `--contribution-level`)

### Risk measures

With `N` trials, losses `L_t` and likelihood ratios `w_t` (`1` without importance sampling), tail probabilities are
estimated as `P(L > x) = 1/N sum_t w_t 1{L_t > x}`. Then

* `VaR_q = min{x : P(L > x) <= 1 - q}`, the lower `q`-quantile. Note that it is not interpolated between trials as the
  `statrs` quantile printed in earlier versions
* `ES_q = VaR_q + E[(L - VaR_q)^+] / (1 - q)`, the mean of the worst `1 - q` of the distribution. Migration losses are
  discrete, so several trials may have the loss `VaR_q`; they are included in the tail with the fraction that fills
  it up to the probability `1 - q`
* The contribution of borrower `b` is `ES_b = E[L_b c_t] / (1 - q)` with the tail indicator `c_t` above (1 beyond
  `VaR_q`, the fraction at `VaR_q`). The contributions add up to `ES_q`
* The incremental value at risk of borrower `b` is `VaR_q(L) - VaR_q(L - L_b)`: the value at risk of the portfolio minus
  the one of the portfolio without the borrower, both from the same trials. The values do not add up to `VaR_q`, and
  can be negative, e.g. if a borrower gains value in the trials around `VaR_q`

### Importance sampling

The iid normals `N` behind the systematic factors are drawn from `N(mu, I)` instead of `N(0, I)` for 90% (default) of the
trials of every chunk (the other 10%, spread evenly, stay unshifted: a defensive mixture that bounds the likelihood
ratios by 10 and keeps the mean and the expected loss per borrower accurate). Each trial carries the likelihood ratio
`w = 1 / (0.1 + 0.9 exp(mu.N - |mu|^2/2))`. The idiosyncratic and risk group variables are not changed, so all
estimators stay unbiased and the model is the same.

`mu` is found by the cross-entropy method: a few pilot runs (with their own seeds), each setting `mu` to the
weighted mean of the normals of the pilot trials with a loss beyond the current threshold, which moves from the 95%
quantile of the pilot towards `VaR` at the target level. On synthetic portfolios with 10 to 100 factors this lowers
the standard deviation of the 99.9% expected shortfall by a factor of 5 to 16 at the same number of trials (25 to
250 times fewer trials for the same accuracy) with no measurable extra time per trial. The gain is smaller for
portfolios dominated by idiosyncratic risk, such as the 12-borrower sample.
`cargo run --release --example tail_risk` compares both on a synthetic portfolio.

`--seed` (default `0`) sets the random number generator. The same input, seed, number of trials and chunk size
always give the same loss distribution, independent of the number of threads. Changing the chunk size changes the
random streams and therefore the individual trials.

Random numbers come from xoshiro256++ with two non-overlapping streams per chunk (one for the systematic risk
factors, one for the risk group and borrower variables). The systematic normals use the ziggurat sampler of
`rand_distr`. The risk group and borrower variables, by far the most random numbers, come from a vectorized
generator seeded from the chunk's second stream: eight xoshiro256++ generators stepped side by side and a ziggurat
sampler (256 layers, Marsaglia & Tsang) whose fast path is evaluated for 64 numbers at once; the rare rejected ones
are completed with a scalar xoshiro256++ stream.

The only borrower of a risk group gets one variable `e` instead of its own and the group variable:
$`\sqrt{1-\epsilon}\,e_1 + \sqrt{\epsilon}\,e_2`$ is then standard normal and independent of everything else, so this
is the same model with one random number less.

A small synthetic portfolio (3 risk factors, 7 risk groups, 12 borrowers, 5 rating classes) is included in
`data/sample` and can be used to try the binary:

```sh
cargo run --release -- --input data/sample --output /tmp --num-trials 20000 --chunk-size 1000 --seed 42
```

The input consists of six files. The files are

`correlation_matrix.csv`
* `risk_factor_1`, `risk_factor_2` - Number index of column and row, respectively. Starts with 0 and must be continuous
* `correlation` - Correlation value. Note that the matrix needs to be symmetric and positive semi-definite

`borrower.csv`
* `borrower_id` - Unique identifier of Borrower (string-like) that is used to map with other files
* `risk_group` - Unique identifier of Risk Group (string-like). Risk Groups share one of the idiosyncratic risk drivers
* `rating` - Current rating, given as index to a vector, i.e. starting at `0` and continuous.
    The last rating class is considered default, although the current implementation does no special treatment of defaults
* `r2` - Correlation to the systematic risk factor, i.e. $\rho$.
* `eps` - Correlation to the risk group, i.e. $\epsilon$.

`risk_factors.csv`
* `borrower_id` - See borrower, must match the other file
* `risk_factor` - Mapping to risk factor of correlation factor
* `weight` - Borrower dependency to the risk factor (relative to the other risk factors)

`transition_probabilities.csv`
* `borrower_id` - See borrower, must match the other file
* `rating` - Resulting rating class
* `probability` - Probability to migrate into this class, must sum to 100%.

`exposures.csv`
* `exposure_id` - Unique identifier of Exposure (string-like) that is used to map with other files
* `borrower_id` - See borrower, must match the other file
* `outstanding` - Current outstanding, not used at the moment

`valuations.csv`
* `exposure_id` - See exposure, must match the other file
* `rating` - Resulting rating class
* `valuation` - Valuation of the exposure given the rating class.

## Python
The directory `python` contains a Python package with bindings of the library, managed with
[uv](https://docs.astral.sh/uv/):

```sh
cd python
uv sync
uv run python -c "import credit_portfolio_model as cpm; print(cpm.Portfolio.from_csv('../data/sample').simulate(100_000).expected_shortfall(0.99))"
```

See [python/README.md](python/README.md) for the API. `uv run cpm-dashboard ../data/sample` shows the loss distribution,
where the risk comes from and what-if scenarios live in the browser while the simulation is running.

## Performance
The simulation processes trials in batches. Per batch, the systematic factors of all trials are computed first, then
each borrower is loaded once and its migrations are evaluated for all trials of the batch, which keeps the per-borrower
data in the cache. Borrowers with identical (normalised) risk factor weights share one systematic factor, and
borrowers with identical migration probabilities share one set of thresholds. Sparse factor weights (a few factors
per borrower, as given in `risk_factors.csv`) are evaluated as sparse dot products; dense weights use a matrix
product.

The losses are evaluated for all trials of a batch at once as the loss in the best rating plus the loss increment of
every migration threshold below the asset value, which vectorizes (unlike a lookup of the loss by rating).

The hot loops (the borrower loop and the normal generator) are compiled for the x86-64 baseline, AVX2 and AVX-512,
and the best version the CPU supports is chosen at run time, so `cargo install` gives the fast version without
`RUSTFLAGS="-C target-cpu=native"`. All versions give the same losses bit for bit. `CPM_SIMD=base` or
`CPM_SIMD=avx2` forces a lower level, e.g. for comparisons.

Where the time goes, for 5,000 borrowers in 4,000 risk groups, 50 factors and 1 to 3 factors per borrower (before
the changes above): about half for the risk group and borrower normals (9,000 per trial), about 40% for asset
values, ratings and losses, under 10% for the systematic factors. Since then single borrower groups save about 3,100
normals per trial, and the generator and loss loop are vectorized: 36.5 to 22 µs per trial on one core, 10.7 to 5.8
µs per trial on 4 cores (Xeon with AVX-512, best of 3 runs of 100,000 trials).

## Benchmarks and tests
`benches/simulate_benchmark.rs` runs `Portfolio::simulate` end to end on deterministic synthetic portfolios
(see `credit_portfolio_model::synthetic`), `examples/timing.rs` gives a quick wall-clock time. `tests/regression.rs`
checks the optimized simulation against a straightforward borrower-by-borrower implementation of the factor model:
identical losses for the same random numbers, and statistically equivalent loss distributions (Kolmogorov-Smirnov
test, expected loss per borrower against the analytical value) for independent random numbers.

```sh
cargo test --release
cargo bench --bench simulate_benchmark
cargo run --release --example timing -- 20000 100 5000 10000
```

### Benchmark data

All benchmark and timing numbers come from synthetic portfolios, not from real data. They are built by
`credit_portfolio_model::synthetic::portfolio` (`src/synthetic.rs`) from a seeded random number generator, so the same
sizes and seed always give exactly the same portfolio on every machine:

* a random positive definite correlation matrix of `K` risk factors
* `B` borrowers spread over `G` risk groups (every group has at least one borrower)
* each borrower loads on `F` randomly chosen risk factors (default 3, i.e. sparse weights) with weights in `[0.1, 1)`,
  `r2` in `[0.05, 0.5)`, `eps` in `[0, 0.6)` and a current rating out of 8 classes (the last one is default) with
  default probabilities from 0.05% to about 12%
* 1 to 3 exposures per borrower with notionals between 10,000 and 1,000,000 and an LGD between 20% and 80%

The benchmarks, `examples/timing.rs` and `examples/tail_risk.rs` generate the portfolio in memory. To get it as the
six input csv files, e.g. to run the binary on it or to compare with another implementation, use

```sh
# OUTPUT_DIR [K] [G] [B] [F] [seed], defaults 100 5000 10000 3 42
cargo run --release --example generate_portfolio -- /tmp/synthetic 100 5000 10000
mkdir -p /tmp/synthetic_out
cargo run --release -- --input /tmp/synthetic --output /tmp/synthetic_out --num-trials 20000 --chunk-size 1000
```

Reading the written files back gives the identical portfolio (`tests/synthetic_csv.rs`). Commands to rerun the
benchmarks (only the Criterion benchmark and the progress overhead example fix their sizes in the code; for the
timing runs pass the sizes you want):

| Run | Command |
|-----|---------|
| Criterion end-to-end benchmark (K=20/B=2,000 and K=100/B=10,000) | `cargo bench --bench simulate_benchmark` |
| Wall-clock timing, `[trials] [K] [G] [B] [F]` | `cargo run --release --example timing -- 20000 100 5000 10000 3` |
| Same with 4,000 borrowers in 2,000 risk groups | `cargo run --release --example timing -- 20000 100 2000 4000` |
| Progress bar overhead (K=100, B=10,000) | `cargo run --release --example progress_overhead -- 20000 5` |
| Importance sampling vs plain Monte Carlo | `cargo run --release --example tail_risk` |

Timings depend on the machine and the number of threads, so compare runs on the same machine only.

## Tests

`cargo test --release` runs, among others, regression tests on `data/sample` (`tests/sample_data.rs`) that pin the
mean, standard deviation and quantiles of the loss distribution for a fixed seed. If a change of the results is
intended, print the new values with `PRINT_GOLDEN=1 cargo test --release --test sample_data -- --nocapture` and update
the constants in the test.

## Documentation

Full API documentation is available on [docs.rs](https://docs.rs/credit_portfolio_model).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

