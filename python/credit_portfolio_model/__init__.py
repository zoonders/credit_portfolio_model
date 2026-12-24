"""Simulation of a factor model to calculate the loss distribution of a credit portfolio."""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import version

from numpy.typing import ArrayLike

from ._core import Contributions, MeanShift, Portfolio, Simulation

__all__ = ["Borrower", "Contributions", "MeanShift", "Portfolio", "Simulation"]
__version__ = version("credit-portfolio-model")


@dataclass(frozen=True, kw_only=True, slots=True, eq=False)
class Borrower:
    """A borrower with its exposures, input of `Portfolio`."""

    id: str
    """Unique identifier"""
    risk_group: str
    """Borrowers with the same risk group share an idiosyncratic risk driver"""
    rating: int
    """Current rating class, starting at 0. The last class is default"""
    r2: float
    """Share of the systematic risk in the asset value, in [0, 1]"""
    eps: float
    """Share of the risk group in the idiosyncratic risk, in [0, 1]"""
    transition_probabilities: ArrayLike
    """Probability to migrate into each rating class, must sum to 1"""
    risk_factors: Mapping[int, float] | ArrayLike
    """Weights of the risk factors: `{factor: weight}` or one weight per factor"""
    valuations: ArrayLike
    """Valuation in each rating class, one row per exposure (or a flat list for one exposure)"""
