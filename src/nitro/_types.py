from __future__ import annotations

import dataclasses
import enum
from typing import Any, Generic, TypeVar

S = TypeVar("S")
R = TypeVar("R", bound="IterationResult[Any]")


class Verdict(enum.Enum):
    """Decision produced by a stopping criterion after observing a sample."""

    CONTINUE = "continue"
    ACCEPT = "accept"
    REJECT = "reject"


@dataclasses.dataclass(frozen=True, slots=True)
class IterationResult(Generic[S]):
    """Base result yielded by a sequential iterator on each observation."""

    value: S
    index: int
    verdict: Verdict
