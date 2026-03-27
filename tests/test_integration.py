"""End-to-end integration test: Bernoulli SPRT."""

from __future__ import annotations

import math
import random

from nitro import AsyncSequentialIterator, SPRTResult, SyncSequentialIterator, Verdict, sprt


def bernoulli_llr(p0: float, p1: float):
    """Return a log-likelihood ratio function for Bernoulli observations."""
    log_ratio_1 = math.log(p1 / p0)
    log_ratio_0 = math.log((1.0 - p1) / (1.0 - p0))

    def _llr(x: int) -> float:
        return log_ratio_1 if x == 1 else log_ratio_0

    return _llr


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------

def test_sync_bernoulli_sprt_accept() -> None:
    """Data drawn from p1 should lead to ACCEPT."""
    rng = random.Random(42)
    p0, p1 = 0.3, 0.6
    criterion = sprt(llr=bernoulli_llr(p0, p1), alpha=0.05, beta=0.10)
    it = SyncSequentialIterator(generate=lambda: int(rng.random() < p1), criterion=criterion)
    samples = list(it)
    assert samples[-1].verdict is Verdict.ACCEPT
    assert len(samples) < 200  # should converge quickly
    # Verify SPRT-specific fields are present
    last = samples[-1]
    assert isinstance(last, SPRTResult)
    assert last.n_observed == len(samples)
    assert last.cumulative_llr >= last.upper_bound


def test_sync_bernoulli_sprt_reject() -> None:
    """Data drawn from p0 should lead to REJECT."""
    rng = random.Random(123)
    p0, p1 = 0.3, 0.6
    criterion = sprt(llr=bernoulli_llr(p0, p1), alpha=0.05, beta=0.10)
    it = SyncSequentialIterator(generate=lambda: int(rng.random() < p0), criterion=criterion)
    samples = list(it)
    assert samples[-1].verdict is Verdict.REJECT
    assert len(samples) < 200
    last = samples[-1]
    assert isinstance(last, SPRTResult)
    assert last.cumulative_llr <= last.lower_bound


# ---------------------------------------------------------------------------
# Async
# ---------------------------------------------------------------------------

async def test_async_bernoulli_sprt_accept() -> None:
    rng = random.Random(42)
    p0, p1 = 0.3, 0.6
    criterion = sprt(llr=bernoulli_llr(p0, p1), alpha=0.05, beta=0.10)
    it = AsyncSequentialIterator(
        generate=lambda: int(rng.random() < p1),
        criterion=criterion,
        concurrency=1,
    )
    samples = []
    async for s in it:
        samples.append(s)
    assert samples[-1].verdict is Verdict.ACCEPT
    assert isinstance(samples[-1], SPRTResult)


async def test_async_bernoulli_sprt_with_concurrency() -> None:
    rng = random.Random(42)
    p0, p1 = 0.3, 0.6
    criterion = sprt(llr=bernoulli_llr(p0, p1), alpha=0.05, beta=0.10)
    it = AsyncSequentialIterator(
        generate=lambda: int(rng.random() < p1),
        criterion=criterion,
        concurrency=4,
    )
    samples = []
    async for s in it:
        samples.append(s)
    assert samples[-1].verdict in (Verdict.ACCEPT, Verdict.REJECT)
    assert len(samples) < 200
    assert isinstance(samples[-1], SPRTResult)
