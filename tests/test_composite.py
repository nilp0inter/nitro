"""Tests for composite stopping criteria (``|`` and ``&`` operators)."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nitro import (
    AllOf,
    AnyOf,
    CompositeResult,
    SyncSequentialIterator,
    Verdict,
    sprt,
)
from conftest import KeyedStopAfterN

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_composite(criterion: AllOf | AnyOf, n_samples: int = 100) -> list[CompositeResult]:
    """Drive a composite criterion with a counter generator."""
    counter = iter(range(n_samples))
    it = SyncSequentialIterator(generate=lambda: next(counter), criterion=criterion)
    return list(it)


# ---------------------------------------------------------------------------
# Unit tests: & (AllOf)
# ---------------------------------------------------------------------------


class TestAllOf:
    def test_runs_until_longest(self) -> None:
        a = KeyedStopAfterN(3, key="a")
        b = KeyedStopAfterN(5, key="b")
        results = _run_composite(a & b)
        assert len(results) == 5

    def test_sub_results_none_after_decision(self) -> None:
        a = KeyedStopAfterN(2, key="a")
        b = KeyedStopAfterN(5, key="b")
        results = _run_composite(a & b)
        # First two steps: both present
        assert results[0].results["a"] is not None
        assert results[1].results["a"] is not None
        # After a decides, its results are None
        assert results[2].results["a"] is None
        assert results[4].results["a"] is None
        # b is present until its own decision
        assert results[4].results["b"] is not None

    def test_default_resolve_accept_if_any_accepted(self) -> None:
        a = KeyedStopAfterN(2, key="a", verdict=Verdict.ACCEPT)
        b = KeyedStopAfterN(3, key="b", verdict=Verdict.REJECT)
        results = _run_composite(a & b)
        assert results[-1].verdict is Verdict.ACCEPT

    def test_default_resolve_reject_if_all_rejected(self) -> None:
        a = KeyedStopAfterN(2, key="a", verdict=Verdict.REJECT)
        b = KeyedStopAfterN(3, key="b", verdict=Verdict.REJECT)
        results = _run_composite(a & b)
        assert results[-1].verdict is Verdict.REJECT

    def test_n_decided_progresses(self) -> None:
        a = KeyedStopAfterN(2, key="a")
        b = KeyedStopAfterN(4, key="b")
        results = _run_composite(a & b)
        assert results[0].n_decided == 0
        assert results[1].n_decided == 1  # a decided
        assert results[3].n_decided == 2  # b decided

    def test_n_total(self) -> None:
        a = KeyedStopAfterN(2, key="a")
        b = KeyedStopAfterN(3, key="b")
        results = _run_composite(a & b)
        assert all(r.n_total == 2 for r in results)


# ---------------------------------------------------------------------------
# Unit tests: | (AnyOf)
# ---------------------------------------------------------------------------


class TestAnyOf:
    def test_stops_at_first_decision(self) -> None:
        a = KeyedStopAfterN(3, key="a")
        b = KeyedStopAfterN(5, key="b")
        results = _run_composite(a | b)
        assert len(results) == 3

    def test_undecided_children_get_none(self) -> None:
        a = KeyedStopAfterN(2, key="a")
        b = KeyedStopAfterN(5, key="b")
        results = _run_composite(a | b)
        # Last result: a decided, b should be None (stopped early)
        assert results[-1].results["a"] is not None
        assert results[-1].results["b"] is None

    def test_reject_does_not_stop_early(self) -> None:
        """A single rejection does not stop AnyOf — it waits for all to decide."""
        a = KeyedStopAfterN(2, key="a", verdict=Verdict.REJECT)
        b = KeyedStopAfterN(5, key="b", verdict=Verdict.ACCEPT)
        results = _run_composite(a | b)
        # a rejects at step 2, but AnyOf continues until b accepts at step 5
        assert len(results) == 5
        assert results[-1].verdict is Verdict.ACCEPT

    def test_all_reject_stops(self) -> None:
        """AnyOf stops with REJECT only when all children have rejected."""
        a = KeyedStopAfterN(2, key="a", verdict=Verdict.REJECT)
        b = KeyedStopAfterN(4, key="b", verdict=Verdict.REJECT)
        results = _run_composite(a | b)
        assert len(results) == 4
        assert results[-1].verdict is Verdict.REJECT


# ---------------------------------------------------------------------------
# Operator flattening
# ---------------------------------------------------------------------------


class TestFlattening:
    def test_or_flattens(self) -> None:
        a = KeyedStopAfterN(1, key="a")
        b = KeyedStopAfterN(1, key="b")
        c = KeyedStopAfterN(1, key="c")
        combined = a | b | c
        assert isinstance(combined, AnyOf)
        assert len(combined._criteria) == 3

    def test_and_flattens(self) -> None:
        a = KeyedStopAfterN(1, key="a")
        b = KeyedStopAfterN(1, key="b")
        c = KeyedStopAfterN(1, key="c")
        combined = a & b & c
        assert isinstance(combined, AllOf)
        assert len(combined._criteria) == 3


# ---------------------------------------------------------------------------
# Nesting
# ---------------------------------------------------------------------------


class TestNesting:
    def test_any_inside_all(self) -> None:
        """(a | b) & c: the AnyOf stops when a or b decides,
        the AllOf continues until both AnyOf and c are done."""
        a = KeyedStopAfterN(2, key="a")
        b = KeyedStopAfterN(5, key="b")
        c = KeyedStopAfterN(4, key="c")
        combined = (a | b) & c
        assert isinstance(combined, AllOf)
        results = _run_composite(combined)
        # AnyOf(a,b) decides at step 2, c decides at step 4
        assert len(results) == 4
        # After AnyOf decides, a and b are None
        assert results[2].results["a"] is None
        assert results[2].results["b"] is None
        # c still active at step 2
        assert results[2].results["c"] is not None

    def test_all_inside_any(self) -> None:
        """(a & b) | c: the AllOf needs both a and b, the AnyOf stops
        when either AllOf or c decides first."""
        a = KeyedStopAfterN(5, key="a")
        b = KeyedStopAfterN(3, key="b")
        c = KeyedStopAfterN(2, key="c")
        combined = (a & b) | c
        assert isinstance(combined, AnyOf)
        results = _run_composite(combined)
        # c decides at step 2, AnyOf stops
        assert len(results) == 2

    def test_nested_keys_are_flat(self) -> None:
        a = KeyedStopAfterN(1, key="a")
        b = KeyedStopAfterN(1, key="b")
        c = KeyedStopAfterN(1, key="c")
        combined = (a | b) & c
        results = _run_composite(combined)
        assert set(results[0].results.keys()) == {"a", "b", "c"}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_duplicate_keys_raise(self) -> None:
        a = KeyedStopAfterN(1, key="x")
        b = KeyedStopAfterN(1, key="x")
        with pytest.raises(ValueError, match="Duplicate key"):
            a & b

    def test_missing_key_raises(self) -> None:
        a = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)  # no key
        b = KeyedStopAfterN(1, key="b")
        with pytest.raises(ValueError, match="no key"):
            a & b

    def test_empty_criteria_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            AnyOf(criteria=[])

    def test_observe_after_decision_raises(self) -> None:
        a = KeyedStopAfterN(1, key="a")
        b = KeyedStopAfterN(1, key="b")
        combined = a & b
        combined.observe(0, index=0)
        with pytest.raises(RuntimeError, match="already reached"):
            combined.observe(0, index=1)


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


class TestReset:
    def test_reset_allows_reuse(self) -> None:
        a = KeyedStopAfterN(2, key="a")
        b = KeyedStopAfterN(3, key="b")
        combined = a & b
        r1 = _run_composite(combined)
        combined.reset()
        r2 = _run_composite(combined)
        assert len(r1) == len(r2) == 3
        for x, y in zip(r1, r2):
            assert x.verdict == y.verdict


# ---------------------------------------------------------------------------
# Hypothesis: property-based tests
# ---------------------------------------------------------------------------

def _keyed_stop(n: int, key: str, verdict: Verdict = Verdict.ACCEPT) -> KeyedStopAfterN:
    return KeyedStopAfterN(n, key=key, verdict=verdict)


@given(
    ns=st.lists(
        st.integers(min_value=1, max_value=20),
        min_size=2,
        max_size=5,
    ),
)
@settings(max_examples=50)
def test_allof_runs_at_least_as_long_as_anyof(ns: list[int]) -> None:
    criteria_all = [_keyed_stop(n, key=f"all_{i}") for i, n in enumerate(ns)]
    criteria_any = [_keyed_stop(n, key=f"any_{i}") for i, n in enumerate(ns)]
    all_combined = AllOf(criteria=criteria_all)
    any_combined = AnyOf(criteria=criteria_any)
    r_all = _run_composite(all_combined)
    r_any = _run_composite(any_combined)
    assert len(r_all) >= len(r_any)


@given(
    ns=st.lists(
        st.integers(min_value=1, max_value=20),
        min_size=2,
        max_size=5,
    ),
)
@settings(max_examples=50)
def test_n_decided_monotonically_increases(ns: list[int]) -> None:
    criteria = [_keyed_stop(n, key=f"c{i}") for i, n in enumerate(ns)]
    results = _run_composite(AllOf(criteria=criteria))
    prev = 0
    for r in results:
        assert r.n_decided >= prev
        prev = r.n_decided


@given(
    ns=st.lists(
        st.integers(min_value=1, max_value=15),
        min_size=2,
        max_size=4,
    ),
)
@settings(max_examples=50)
def test_reset_idempotence(ns: list[int]) -> None:
    criteria = [_keyed_stop(n, key=f"c{i}") for i, n in enumerate(ns)]
    combined = AllOf(criteria=criteria)
    r1 = _run_composite(combined)
    combined.reset()
    r2 = _run_composite(combined)
    assert len(r1) == len(r2)
    for x, y in zip(r1, r2):
        assert x.verdict == y.verdict
        assert set(x.results.keys()) == set(y.results.keys())


@given(
    ns=st.lists(
        st.integers(min_value=1, max_value=15),
        min_size=2,
        max_size=4,
    ),
)
@settings(max_examples=50)
def test_key_set_stability(ns: list[int]) -> None:
    criteria = [_keyed_stop(n, key=f"c{i}") for i, n in enumerate(ns)]
    combined = AllOf(criteria=criteria)
    keys_before = combined._get_keys()
    _run_composite(combined)
    keys_after = combined._get_keys()
    assert keys_before == keys_after
    combined.reset()
    keys_reset = combined._get_keys()
    assert keys_before == keys_reset


@given(
    ns=st.lists(
        st.integers(min_value=1, max_value=15),
        min_size=2,
        max_size=4,
    ),
)
@settings(max_examples=50)
def test_flat_dict_completeness(ns: list[int]) -> None:
    criteria = [_keyed_stop(n, key=f"c{i}") for i, n in enumerate(ns)]
    combined = AllOf(criteria=criteria)
    expected_keys = combined._get_keys()
    results = _run_composite(combined)
    for r in results:
        assert set(r.results.keys()) == expected_keys


# ---------------------------------------------------------------------------
# Integration with SPRT
# ---------------------------------------------------------------------------


def _bernoulli_llr(p0: float, p1: float):
    log_r1 = math.log(p1 / p0)
    log_r0 = math.log((1.0 - p1) / (1.0 - p0))
    return lambda x: log_r1 if x == 1 else log_r0


class TestSPRTIntegration:
    def test_two_sprt_with_sync_iterator(self) -> None:
        import random

        rng = random.Random(42)
        strategy = (
            sprt(key="heads", llr=_bernoulli_llr(0.5, 0.7), alpha=0.05, beta=0.10)
            & sprt(key="tails", llr=_bernoulli_llr(0.5, 0.3), alpha=0.05, beta=0.10)
        )
        it = SyncSequentialIterator(
            generate=lambda: int(rng.random() < 0.7),
            criterion=strategy,
        )
        results = list(it)
        assert len(results) > 0
        last = results[-1]
        assert last.verdict is not Verdict.CONTINUE
        assert "heads" in last.results
        assert "tails" in last.results

    def test_sprt_any_stops_early(self) -> None:
        import random

        rng = random.Random(42)
        strategy = (
            sprt(key="heads", llr=_bernoulli_llr(0.5, 0.7), alpha=0.05, beta=0.10)
            | sprt(key="tails", llr=_bernoulli_llr(0.5, 0.3), alpha=0.05, beta=0.10)
        )
        it = SyncSequentialIterator(
            generate=lambda: int(rng.random() < 0.7),
            criterion=strategy,
        )
        results = list(it)
        assert len(results) > 0
        last = results[-1]
        assert last.verdict is not Verdict.CONTINUE


class TestAsyncIntegration:
    async def test_two_sprt_async(self) -> None:
        import random

        from nitro import AsyncSequentialIterator

        rng = random.Random(42)
        strategy = (
            sprt(key="heads", llr=_bernoulli_llr(0.5, 0.7), alpha=0.05, beta=0.10)
            & sprt(key="tails", llr=_bernoulli_llr(0.5, 0.3), alpha=0.05, beta=0.10)
        )
        it = AsyncSequentialIterator(
            generate=lambda: int(rng.random() < 0.7),
            criterion=strategy,
        )
        results = [r async for r in it]
        assert len(results) > 0
        assert results[-1].verdict is not Verdict.CONTINUE
