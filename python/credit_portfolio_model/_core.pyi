from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from typing import final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import Borrower

__all__ = ["Contributions", "MeanShift", "Portfolio", "Simulation"]

@final
class Portfolio:
    """Portfolio of borrowers with correlated rating migrations.

    Results per borrower are in the order of `borrower_ids`: sorted by risk group, and in the
    order of the input within a risk group.
    """

    def __new__(cls, correlation: ArrayLike, borrowers: Sequence[Borrower]) -> Portfolio:
        """Build a portfolio from the correlation matrix of the risk factors and its borrowers.

        Raises `ValueError` if the input is invalid.
        """

    @staticmethod
    def from_csv(path: str | PathLike[str]) -> Portfolio:
        """Read the six input csv files of the command line tool from directory `path`."""

    @staticmethod
    def synthetic(
        *,
        num_risk_factors: int = 20,
        num_risk_groups: int = 1_000,
        num_borrowers: int = 2_000,
        num_ratings: int = 8,
        factors_per_borrower: int = 3,
        seed: int = 42,
    ) -> Portfolio:
        """Random but reproducible portfolio for tests and benchmarks."""

    @property
    def borrower_ids(self) -> list[str]: ...
    @property
    def risk_group_ids(self) -> list[str]: ...
    @property
    def num_borrowers(self) -> int: ...
    @property
    def num_risk_groups(self) -> int: ...
    @property
    def num_risk_factors(self) -> int: ...
    @property
    def correlation(self) -> NDArray[np.float64]: ...
    @property
    def expected_loss(self) -> float:
        """Analytical expected loss."""

    @property
    def borrower_expected_loss(self) -> NDArray[np.float64]:
        """Analytical expected loss per borrower."""

    @property
    def borrower_value(self) -> NDArray[np.float64]:
        """Current valuation of all exposures per borrower."""

    @property
    def borrower_risk_group(self) -> list[str]:
        """Risk group per borrower."""

    def borrower(self, id: str) -> Borrower:
        """All input data of one borrower."""

    def asset_correlation(self, id: str) -> NDArray[np.float64]:
        """Correlation of the asset value of a borrower with those of all borrowers.

        It follows from `r2`, `eps`, the risk factors and the risk groups, without simulation.
        """

    def risk_group_correlation(self, id: str) -> NDArray[np.float64]:
        """Correlation of the asset value of a risk group with those of all risk groups.

        The asset value of a group is the sum of those of its borrowers, weighted with their current
        value. The result is in the order of `risk_group_ids`.
        """

    def scenario(
        self,
        *,
        scale: Mapping[str, float] | None = None,
        factor_shift: ArrayLike | None = None,
        downgrade: int = 0,
    ) -> Portfolio:
        """This portfolio with resized borrowers or under stress, with the same `borrower_ids`.

        Simulated with the same trials, chunk size and seed, every borrower gets the same random
        numbers, so the difference of the results is the effect of the scenario.

        `scale` maps borrower ids to a factor on their valuations, `0` removes a borrower.
        `factor_shift` is added to the risk factors, one value per factor: with positive weights,
        positive values lead to worse ratings. `downgrade` is the number of rating classes all
        borrowers get worse, at most to the last one before default. They get the average
        transition probabilities of the borrowers now in the new class (if there are none: of the
        nearest worse class with borrowers, or else the nearest better one). Losses
        are relative to the valuation in the current class.
        """

    def simulate(
        self,
        num_trials: int,
        *,
        chunk_size: int = 10_000,
        seed: int = 0,
        shift: MeanShift | None = None,
        progress: bool = False,
    ) -> Simulation:
        """Simulate the portfolio loss, in parallel on all cores.

        The result depends on `num_trials`, `chunk_size` and `seed`, not on the number of threads.
        `shift` turns on importance sampling, see `calibrate_shift`. `progress` draws a progress
        bar on the stderr of the process.
        """

    def calibrate_shift(
        self,
        level: float = 0.999,
        *,
        pilot_trials: int = 100_000,
        iterations: int = 4,
        rare_fraction: float = 0.05,
        defensive: float = 0.1,
        chunk_size: int = 10_000,
        seed: int = 0,
        progress: bool = False,
    ) -> MeanShift:
        """Find the importance sampling shift for the tail at confidence level `level`.

        Runs at most `iterations` pilot simulations of `pilot_trials` trials. `defensive` is the
        share of trials that stay unshifted. The same `seed` can be used for `simulate`, the
        pilot runs derive their own seeds from it.
        """

@final
class MeanShift:
    """Shift of the systematic factors for importance sampling."""

    def __new__(cls, mu: ArrayLike, *, defensive: float = 0.1) -> MeanShift: ...
    @property
    def mu(self) -> NDArray[np.float64]:
        """Shift of the independent normals behind the risk factors (read-only)."""

    @property
    def defensive(self) -> float:
        """Share of trials that stay unshifted."""

@final
class Simulation:
    """Simulated loss distribution. The arrays are read-only views, use `.copy()` to modify."""

    @property
    def losses(self) -> NDArray[np.float64]:
        """Portfolio loss of every trial, in trial order."""

    @property
    def weights(self) -> NDArray[np.float64] | None:
        """Likelihood ratio of every trial, `None` without importance sampling."""

    @property
    def borrower_expected_loss(self) -> NDArray[np.float64]:
        """Simulated expected loss per borrower, in the order of `borrower_ids`."""

    @property
    def borrower_ids(self) -> list[str]: ...
    @property
    def num_trials(self) -> int: ...
    @property
    def chunk_size(self) -> int: ...
    @property
    def seed(self) -> int: ...
    @property
    def mean(self) -> float:
        """Mean loss (weighted with importance sampling, like all risk measures)."""

    @property
    def std_dev(self) -> float: ...
    @property
    def total_weight(self) -> float:
        """Mean likelihood ratio, close to 1 if the importance sampling works well."""

    @property
    def effective_sample_size(self) -> float: ...
    def value_at_risk(self, level: float) -> float:
        """Value at risk: the lower `level`-quantile of the loss, not interpolated."""

    def expected_shortfall(self, level: float) -> float:
        """Expected shortfall: the mean of the worst `1 - level` of the losses."""

    def extend(self, num_trials: int) -> Simulation:
        """Simulation with `num_trials` more trials, this one is not changed.

        The result is the same as simulating all trials at once. The number of trials so far must
        be a multiple of `chunk_size`.
        """

    def tail_losses(
        self, level: float, *, first_trial: int = 0, num_trials: int | None = None
    ) -> NDArray[np.float64]:
        """Sum of the losses of every borrower over the trials in the tail beyond `level`.

        Divided by `(1 - level) * num_trials` of the simulation, this is `es_contributions`. It can
        be summed up over parts of the trials, which must be full chunks of `chunk_size` trials.
        Every part takes about as long as simulating its trials.
        """

    def tail_migrations(
        self, level: float, *, first_trial: int = 0, num_trials: int | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """`tail_losses` and the rating migrations of every borrower in the same trials.

        The migrations have one row per borrower and one column per rating class: the (weighted)
        number of trials in the tail in which the borrower ends up in the class. Divide the rows by
        their sum to get the migration probabilities in the tail.
        """

    def tail_trials(self, level: float) -> NDArray[np.int64]:
        """Indices of the trials beyond `level`, the largest loss first."""

    def tail_profile(
        self, level: float, part: ArrayLike, *, first_trial: int = 0, num_trials: int | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """`tail_migrations`, and how the losses of the borrowers change over the tail.

        `part` assigns all trials of the simulation to a part `0, 1, ...` of the tail, e.g. by their
        position in `tail_trials`. It does not matter for trials outside of the tail.
        Returns `(losses, migrations, profile, weights)`: `profile` has the (weighted) sum of the
        losses of every borrower (rows) in every part (columns), `weights` the summed weights of the
        trials per part. So `profile / weights` are the mean losses.
        """

    def es_contributions(self, level: float, *, progress: bool = False) -> Contributions:
        """Contributions of the borrowers to the expected shortfall at `level`.

        Simulates the same trials a second time, so it takes about as long as `simulate`.
        """

    def incremental_value_at_risk(
        self,
        level: float,
        *,
        progress: bool = False,
        callback: Callable[[float], object] | None = None,
    ) -> NDArray[np.float64]:
        """Value at risk minus the value at risk of the portfolio without the borrower.

        One value per borrower, in the order of `borrower_ids`. Both use the same trials, which are
        simulated a second time. Unlike `es_contributions`, the values do not add up to the risk
        of the portfolio. `callback` is called about every 50 ms with the finished share of the
        work; an exception in it, or Ctrl-C, ends the computation.
        """

    def incremental_value_at_risk_with_error(
        self,
        level: float,
        *,
        progress: bool = False,
        callback: Callable[[float], object] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """`incremental_value_at_risk` and the standard errors of its values.

        The errors are the uncertainty due to the limited number of trials. They are `nan` if
        there are too few trials beyond `level` to estimate them.
        """

    def factor_contributions(
        self, level: float, *, max_trials: int = 2_000
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Split of `es_contributions` by risk factor: `(contributions, baseline, factor_mean)`.

        `contributions` has one row per borrower and one column per risk factor: what the factor
        adds to the expected loss of the borrower in the trials beyond `level`. `baseline` is the
        expected loss per borrower with all factors at their average, and `factor_mean` the mean
        of every factor in the tail. What is missing up to `es_contributions` is due to the
        borrower itself and its risk group.
        At most about `max_trials` trials, spread evenly over the tail, are evaluated.
        """

    def risk_group_contributions(self, level: float, *, max_trials: int = 2_000) -> NDArray[np.float64]:
        """What the common risk driver of its risk group adds to `es_contributions`, per borrower.

        It is the additional expected loss in the trials beyond `level` if not only the risk factors
        are known, but also the risk driver of the group. The rest of `es_contributions`, after
        this and `factor_contributions`, is due to the borrower alone. It is 0 for the only borrower
        of a group. At most about `max_trials` trials, spread evenly over the tail, are evaluated.
        """

    def trial_losses(self, trials: ArrayLike) -> NDArray[np.float64]:
        """Loss of every borrower in single trials: one row per trial index, one column per borrower.

        Only the chunks with these trials are simulated again, so a few trials are fast.
        """

@final
class Contributions:
    """Contributions of the borrowers to the expected shortfall (Euler allocation)."""

    @property
    def level(self) -> float: ...
    @property
    def value_at_risk(self) -> float: ...
    @property
    def expected_shortfall(self) -> float: ...
    @property
    def borrower_ids(self) -> list[str]: ...
    @property
    def values(self) -> NDArray[np.float64]:
        """Contribution per borrower, adds up to `expected_shortfall` (read-only)."""
