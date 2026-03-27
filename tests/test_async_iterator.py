"""Tests for AsyncSequentialIterator."""

from __future__ import annotations

import asyncio

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nitro import AsyncSequentialIterator, Verdict

from conftest import StopAfterN


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _collect(it: AsyncSequentialIterator[int]) -> list[int]:
    results = []
    async for sample in it:
        results.append(sample.index)
    return results


# ---------------------------------------------------------------------------
# Basic behaviour (concurrency=1)
# ---------------------------------------------------------------------------

async def test_yields_exact_count() -> None:
    it = AsyncSequentialIterator(generate=lambda: 1, criterion=StopAfterN(5))
    indices = await _collect(it)
    assert len(indices) == 5


async def test_sequential_indices() -> None:
    it = AsyncSequentialIterator(generate=lambda: 0, criterion=StopAfterN(4))
    indices = await _collect(it)
    assert indices == [0, 1, 2, 3]


async def test_last_sample_terminal() -> None:
    it = AsyncSequentialIterator(generate=lambda: 0, criterion=StopAfterN(3))
    samples = []
    async for s in it:
        samples.append(s)
    for s in samples[:-1]:
        assert s.verdict is Verdict.CONTINUE
    assert samples[-1].verdict is Verdict.ACCEPT


async def test_stop_async_iteration() -> None:
    it = AsyncSequentialIterator(generate=lambda: 0, criterion=StopAfterN(1))
    await it.__anext__()
    with pytest.raises(StopAsyncIteration):
        await it.__anext__()


# ---------------------------------------------------------------------------
# Async generate function
# ---------------------------------------------------------------------------

async def test_async_generate() -> None:
    async def gen() -> int:
        return 7

    it = AsyncSequentialIterator(generate=gen, criterion=StopAfterN(3))
    samples = []
    async for s in it:
        samples.append(s)
    assert len(samples) == 3
    assert all(s.value == 7 for s in samples)


# ---------------------------------------------------------------------------
# Concurrency > 1
# ---------------------------------------------------------------------------

async def test_concurrency_preserves_order() -> None:
    counter = 0

    async def gen() -> int:
        nonlocal counter
        counter += 1
        return counter

    it = AsyncSequentialIterator(generate=gen, criterion=StopAfterN(6), concurrency=3)
    samples = []
    async for s in it:
        samples.append(s)
    assert [s.index for s in samples] == list(range(len(samples)))
    assert len(samples) == 6


async def test_concurrency_stops_early() -> None:
    """With concurrency=4 and limit=3, should still yield exactly 3."""
    it = AsyncSequentialIterator(
        generate=lambda: 0,
        criterion=StopAfterN(3),
        concurrency=4,
    )
    samples = []
    async for s in it:
        samples.append(s)
    assert len(samples) == 3


async def test_concurrency_validation() -> None:
    with pytest.raises(ValueError, match="concurrency"):
        AsyncSequentialIterator(generate=lambda: 0, criterion=StopAfterN(1), concurrency=0)


# ---------------------------------------------------------------------------
# Hypothesis
# ---------------------------------------------------------------------------

@given(
    n=st.integers(min_value=1, max_value=50),
    conc=st.integers(min_value=1, max_value=8),
)
@settings(max_examples=30)
def test_count_matches_criterion(n: int, conc: int) -> None:
    async def run() -> None:
        it = AsyncSequentialIterator(
            generate=lambda: 0, criterion=StopAfterN(n), concurrency=conc
        )
        samples = []
        async for s in it:
            samples.append(s)
        # With batching, we might get more samples than n if a batch
        # generates extras before the criterion triggers. But with
        # StopAfterN observing in order, exactly n should be yielded.
        assert len(samples) == n
        assert samples[-1].verdict is not Verdict.CONTINUE

    asyncio.run(run())
