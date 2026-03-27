"""Tests for SyncSequentialIterator."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nitro import IterationResult, SyncSequentialIterator, Verdict

from conftest import StopAfterN


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------

def test_yields_exact_count() -> None:
    n = 5
    it = SyncSequentialIterator(generate=lambda: 1, criterion=StopAfterN(n))
    samples = list(it)
    assert len(samples) == n


def test_sequential_indices() -> None:
    it = SyncSequentialIterator(generate=lambda: 0, criterion=StopAfterN(4))
    indices = [s.index for s in it]
    assert indices == [0, 1, 2, 3]


def test_last_sample_has_terminal_verdict() -> None:
    it = SyncSequentialIterator(generate=lambda: 0, criterion=StopAfterN(3))
    samples = list(it)
    for s in samples[:-1]:
        assert s.verdict is Verdict.CONTINUE
    assert samples[-1].verdict is Verdict.ACCEPT


def test_terminal_verdict_type_propagated() -> None:
    it = SyncSequentialIterator(
        generate=lambda: 0,
        criterion=StopAfterN(2, verdict=Verdict.REJECT),
    )
    samples = list(it)
    assert samples[-1].verdict is Verdict.REJECT


# ---------------------------------------------------------------------------
# Iterator protocol
# ---------------------------------------------------------------------------

def test_stop_iteration_after_exhaustion() -> None:
    it = SyncSequentialIterator(generate=lambda: 0, criterion=StopAfterN(1))
    next(it)
    with pytest.raises(StopIteration):
        next(it)


def test_works_in_for_loop() -> None:
    values: list[IterationResult[int]] = []
    for sample in SyncSequentialIterator(generate=lambda: 42, criterion=StopAfterN(3)):
        values.append(sample)
    assert len(values) == 3
    assert all(s.value == 42 for s in values)


# ---------------------------------------------------------------------------
# Hypothesis
# ---------------------------------------------------------------------------

@given(n=st.integers(min_value=1, max_value=200))
@settings(max_examples=50)
def test_count_matches_criterion(n: int) -> None:
    it = SyncSequentialIterator(generate=lambda: 0, criterion=StopAfterN(n))
    samples = list(it)
    assert len(samples) == n
    assert samples[-1].verdict is not Verdict.CONTINUE
