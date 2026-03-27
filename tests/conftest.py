"""Shared test fixtures."""

from __future__ import annotations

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
