from __future__ import annotations

import asyncio
import inspect
from collections import deque
from collections.abc import AsyncIterator
from typing import Any, Awaitable, Callable, Generic, TypeVar, Union

from nitro._criterion import StoppingCriterion
from nitro._types import IterationResult, Verdict

S = TypeVar("S")
R = TypeVar("R", bound=IterationResult[Any])

GenerateFn = Union[Callable[[], S], Callable[[], Awaitable[S]]]


class AsyncSequentialIterator(Generic[S, R], AsyncIterator[R]):
    """Async iterator that generates samples until a criterion decides.

    Parameters
    ----------
    generate:
        Sync or async callable that produces one sample per call.
    criterion:
        A :class:`~nitro.StoppingCriterion` that decides when to stop.
    concurrency:
        Maximum number of samples generated in parallel per batch.
        Defaults to ``1`` (sequential).
    """

    def __init__(
        self,
        generate: GenerateFn[S],
        criterion: StoppingCriterion[S, R],
        concurrency: int = 1,
    ) -> None:
        if concurrency < 1:
            raise ValueError(f"concurrency must be >= 1, got {concurrency}")

        self._generate: Any = generate
        self._criterion = criterion
        self._concurrency = concurrency
        self._is_async = inspect.iscoroutinefunction(generate)
        self._index: int = 0
        self._done: bool = False
        self._buffer: deque[R] = deque()

    def __aiter__(self) -> AsyncSequentialIterator[S, R]:
        return self

    async def __anext__(self) -> R:
        if not self._buffer:
            if self._done:
                raise StopAsyncIteration
            await self._fill_buffer()
            if not self._buffer:
                raise StopAsyncIteration

        return self._buffer.popleft()

    async def _invoke_generate(self) -> S:
        if self._is_async:
            return await self._generate()  # type: ignore[no-any-return]
        return await asyncio.to_thread(self._generate)  # type: ignore[no-any-return]

    async def _fill_buffer(self) -> None:
        coros = [self._invoke_generate() for _ in range(self._concurrency)]
        values: list[S] = await asyncio.gather(*coros)

        for value in values:
            result = self._criterion.observe(value, index=self._index)
            self._buffer.append(result)
            self._index += 1
            if result.verdict is not Verdict.CONTINUE:
                self._done = True
                break
