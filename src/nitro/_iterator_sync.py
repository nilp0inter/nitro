from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Callable, Generic, TypeVar

from nitro._criterion import StoppingCriterion
from nitro._types import IterationResult, Verdict

S = TypeVar("S")
R = TypeVar("R", bound=IterationResult[Any])


class SyncSequentialIterator(Generic[S, R], Iterator[R]):
    """Synchronous iterator that generates samples until a criterion decides."""

    def __init__(
        self,
        generate: Callable[[], S],
        criterion: StoppingCriterion[S, R],
    ) -> None:
        self._generate = generate
        self._criterion = criterion
        self._index: int = 0
        self._done: bool = False

    def __iter__(self) -> SyncSequentialIterator[S, R]:
        return self

    def __next__(self) -> R:
        if self._done:
            raise StopIteration

        value = self._generate()
        result = self._criterion.observe(value, index=self._index)
        self._index += 1

        if result.verdict is not Verdict.CONTINUE:
            self._done = True

        return result
