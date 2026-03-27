"""Tests for the SPRT stopping criterion."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nitro import SPRT, Verdict, sprt


# ---------------------------------------------------------------------------
# Boundary computation
# ---------------------------------------------------------------------------

def test_boundaries_known_values() -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)
    expected_lower = math.log(0.10 / 0.95)
    expected_upper = math.log(0.90 / 0.05)
    assert math.isclose(criterion.lower_bound, expected_lower)
    assert math.isclose(criterion.upper_bound, expected_upper)


@given(data=st.data())
def test_lower_negative_upper_positive(data: st.DataObject) -> None:
    alpha = data.draw(st.floats(min_value=0.001, max_value=0.499))
    beta = data.draw(st.floats(min_value=0.001, max_value=min(0.999, 0.999 - alpha)))
    criterion = sprt(llr=lambda x: x, alpha=alpha, beta=beta)
    assert criterion.lower_bound < 0.0
    assert criterion.upper_bound > 0.0


# ---------------------------------------------------------------------------
# Deterministic sequences
# ---------------------------------------------------------------------------

def test_accept_on_large_positive_llr() -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)
    result = criterion.observe(criterion.upper_bound + 1.0, index=0)
    assert result.verdict is Verdict.ACCEPT


def test_reject_on_large_negative_llr() -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)
    result = criterion.observe(criterion.lower_bound - 1.0, index=0)
    assert result.verdict is Verdict.REJECT


def test_continue_when_inside_bounds() -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)
    result = criterion.observe(0.0, index=0)
    assert result.verdict is Verdict.CONTINUE


def test_accumulation() -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)
    step = criterion.upper_bound / 3.0
    assert criterion.observe(step, index=0).verdict is Verdict.CONTINUE
    assert criterion.observe(step, index=1).verdict is Verdict.CONTINUE
    result = criterion.observe(step, index=2)
    assert result.verdict is Verdict.ACCEPT  # 3*step >= upper


# ---------------------------------------------------------------------------
# SPRTResult fields
# ---------------------------------------------------------------------------

def test_result_contains_statistical_snapshot() -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)
    result = criterion.observe(1.0, index=0)
    assert result.cumulative_llr == 1.0
    assert result.lower_bound == criterion.lower_bound
    assert result.upper_bound == criterion.upper_bound
    assert result.n_observed == 1
    assert result.value == 1.0
    assert result.index == 0


def test_result_cumulative_llr_accumulates() -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)
    r1 = criterion.observe(0.1, index=0)
    r2 = criterion.observe(0.2, index=1)
    assert math.isclose(r1.cumulative_llr, 0.1)
    assert math.isclose(r2.cumulative_llr, 0.3)
    assert r2.n_observed == 2


# ---------------------------------------------------------------------------
# max_samples
# ---------------------------------------------------------------------------

def test_max_samples_forces_reject() -> None:
    criterion = sprt(llr=lambda _: 0.0, alpha=0.05, beta=0.10, max_samples=3)
    assert criterion.observe(0, index=0).verdict is Verdict.CONTINUE
    assert criterion.observe(0, index=1).verdict is Verdict.CONTINUE
    assert criterion.observe(0, index=2).verdict is Verdict.REJECT


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

def test_reset_clears_state() -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)
    criterion.observe(criterion.upper_bound + 1.0, index=0)
    criterion.reset()
    assert criterion.cumulative_llr == 0.0
    assert criterion.n_observed == 0
    # Should be usable again
    assert criterion.observe(0.0, index=0).verdict is Verdict.CONTINUE


# ---------------------------------------------------------------------------
# Error after decision
# ---------------------------------------------------------------------------

def test_observe_after_decision_raises() -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10)
    criterion.observe(criterion.upper_bound + 1.0, index=0)
    with pytest.raises(RuntimeError):
        criterion.observe(0.0, index=1)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        sprt(llr=lambda x: x, alpha=alpha, beta=0.10)


@pytest.mark.parametrize("beta", [0.0, 1.0, -0.1, 1.5])
def test_invalid_beta(beta: float) -> None:
    with pytest.raises(ValueError, match="beta"):
        sprt(llr=lambda x: x, alpha=0.05, beta=beta)


def test_invalid_max_samples() -> None:
    with pytest.raises(ValueError, match="max_samples"):
        sprt(llr=lambda x: x, max_samples=0)


# ---------------------------------------------------------------------------
# Hypothesis: reset idempotence
# ---------------------------------------------------------------------------

@given(
    values=st.lists(st.floats(min_value=-1.0, max_value=1.0), min_size=1, max_size=20),
)
@settings(max_examples=50)
def test_reset_produces_same_result(values: list[float]) -> None:
    criterion = sprt(llr=lambda x: x, alpha=0.05, beta=0.10, max_samples=len(values))
    verdicts_1 = []
    for i, v in enumerate(values):
        result = criterion.observe(v, index=i)
        verdicts_1.append(result.verdict)
        if result.verdict is not Verdict.CONTINUE:
            break

    criterion.reset()

    verdicts_2 = []
    for i, v in enumerate(values[: len(verdicts_1)]):
        result = criterion.observe(v, index=i)
        verdicts_2.append(result.verdict)
        if result.verdict is not Verdict.CONTINUE:
            break

    assert verdicts_1 == verdicts_2
