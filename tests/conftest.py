"""Shared test fixtures."""

from __future__ import annotations

from nitro._composite import _Combinable
from nitro._types import IterationResult, Verdict


class StopAfterN:
    """Trivial criterion that stops after *n* observations."""

    def __init__(self, n: int, *, verdict: Verdict = Verdict.ACCEPT) -> None:
        self._limit = n
        self._terminal = verdict
        self._count = 0
        self._decided = False

    def observe(self, sample: object, *, index: int) -> IterationResult[object]:
        if self._decided:
            raise RuntimeError("Already decided")
        self._count += 1
        if self._count >= self._limit:
            self._decided = True
            return IterationResult(value=sample, index=index, verdict=self._terminal)
        return IterationResult(value=sample, index=index, verdict=Verdict.CONTINUE)

    def reset(self) -> None:
        self._count = 0
        self._decided = False


class KeyedStopAfterN(_Combinable):
    """``StopAfterN`` with a *key* and ``_Combinable`` support for composite tests."""

    def __init__(
        self,
        n: int,
        *,
        key: str,
        verdict: Verdict = Verdict.ACCEPT,
    ) -> None:
        self._inner = StopAfterN(n, verdict=verdict)
        self._key = key

    @property
    def key(self) -> str:
        return self._key

    def _get_keys(self) -> frozenset[str]:
        return frozenset({self._key})

    def observe(self, sample: object, *, index: int) -> IterationResult[object]:
        return self._inner.observe(sample, index=index)

    def reset(self) -> None:
        self._inner.reset()
