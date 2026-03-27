from __future__ import annotations

from typing import Any, Protocol, TypeVar, runtime_checkable

from nitro._types import IterationResult

S_contra = TypeVar("S_contra", contravariant=True)
R_co = TypeVar("R_co", covariant=True, bound=IterationResult[Any])


@runtime_checkable
class StoppingCriterion(Protocol[S_contra, R_co]):
    """Protocol that all sequential stopping rules must satisfy."""

    def observe(self, sample: S_contra, *, index: int) -> R_co:
        """Ingest one sample and return the iteration result."""
        ...

    def reset(self) -> None:
        """Clear internal state so the criterion can be reused."""
        ...
