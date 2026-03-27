# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is Nitro?

A Python library for sequential analysis iterators implementing statistical stopping rules (e.g., SPRT). It provides sync and async sampling loops that stop when statistical evidence is sufficient to accept or reject a hypothesis.

## Commands

```bash
# Install for development
pip install -e ".[dev]"

# Run all tests
pytest tests/ -v

# Run a specific test file
pytest tests/test_sprt.py -v

# Run a specific test function
pytest tests/test_sprt.py::test_boundaries_known_values -v

# Run tests matching a pattern
pytest tests/ -k "bernoulli" -v

# Type checking
mypy src/
```

## Architecture

The library is protocol-based and generic over sample type `S` and result type `R`.

**Core flow:** A generate function produces samples → an iterator feeds them to a `StoppingCriterion` → the criterion returns a `Verdict` (CONTINUE/ACCEPT/REJECT) → the iterator yields `IterationResult`s and stops on a terminal verdict.

**Key abstractions:**
- `StoppingCriterion[S, R]` — Protocol requiring `observe(sample, *, index) -> R` and `reset()`. Any class implementing this works as a criterion.
- `SyncSequentialIterator` / `AsyncSequentialIterator` — Iterator wrappers that drive the generate→observe loop. The async variant supports `concurrency` for parallel sample generation with ordered delivery via deque buffering.
- `SPRT` — Sequential Probability Ratio Test implementation under `algorithms/sprt/`. Accumulates log-likelihood ratios against Wald boundaries. Created via the `sprt()` factory function.

**Type conventions:** Uses `S_contra` (contravariant sample) and `R_co` (covariant result) TypeVars. All result dataclasses are `frozen=True, slots=True`.

## Testing

pytest with hypothesis for property-based testing. pytest-asyncio with `asyncio_mode="auto"` (no manual marks needed). Test fixtures in `conftest.py` include `StopAfterN`, a trivial criterion for testing iterator behavior independently of real algorithms.

## Code Conventions

- `from __future__ import annotations` in every module
- Private modules use `_` prefix (`_types.py`, `_criterion.py`, etc.)
- Strict mypy enabled — all code must pass `mypy src/`
- Python ≥3.11 required
