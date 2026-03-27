from __future__ import annotations

import dataclasses
from typing import Generic, TypeVar

from nitro._types import IterationResult

S = TypeVar("S")


@dataclasses.dataclass(frozen=True, slots=True)
class SPRTResult(IterationResult[S], Generic[S]):
    """Iteration result specific to the SPRT algorithm.

    Contains the full statistical snapshot after each observation,
    suitable for plotting the cumulative log-likelihood ratio against
    the decision boundaries.
    """

    cumulative_llr: float
    lower_bound: float
    upper_bound: float
    n_observed: int
