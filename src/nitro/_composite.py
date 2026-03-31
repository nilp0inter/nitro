from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Generic, TypeVar

from nitro._types import IterationResult, Verdict

S = TypeVar("S")


def _default_resolve(verdicts: Sequence[Verdict]) -> Verdict:
    """ACCEPT if any sub-criterion accepted, else REJECT."""
    return (
        Verdict.ACCEPT
        if any(v is Verdict.ACCEPT for v in verdicts)
        else Verdict.REJECT
    )


@dataclasses.dataclass(frozen=True, slots=True)
class CompositeResult(IterationResult[S], Generic[S]):
    """Result from a composite criterion observation.

    Attributes
    ----------
    results:
        Flat mapping from leaf criterion key to its result for this step,
        or ``None`` if that criterion has already reached a terminal verdict.
    n_decided:
        Number of leaf criteria that have reached a decision so far.
    n_total:
        Total number of leaf criteria.
    """

    results: Mapping[str, IterationResult[S] | None]
    n_decided: int
    n_total: int


# ---------------------------------------------------------------------------
# Mixin
# ---------------------------------------------------------------------------


class _Combinable:
    """Mixin providing ``|`` and ``&`` operators for combining criteria."""

    def _get_keys(self) -> frozenset[str]:
        raise NotImplementedError

    def __or__(self, other: _Combinable) -> AnyOf[Any]:
        if not isinstance(other, _Combinable):
            return NotImplemented
        left = _flatten(self, AnyOf)
        right = _flatten(other, AnyOf)
        return AnyOf(criteria=left + right)

    def __and__(self, other: _Combinable) -> AllOf[Any]:
        if not isinstance(other, _Combinable):
            return NotImplemented
        left = _flatten(self, AllOf)
        right = _flatten(other, AllOf)
        return AllOf(criteria=left + right)


def _flatten(node: _Combinable, composite_type: type) -> list[Any]:
    """Flatten a node into its children if it matches *composite_type*."""
    if isinstance(node, composite_type):
        return list(node._criteria)  # type: ignore[attr-defined]
    return [node]


def _collect_keys(criteria: Sequence[Any]) -> frozenset[str]:
    """Collect all leaf keys, raising on duplicates or missing keys."""
    all_keys: list[str] = []
    for c in criteria:
        keys = c._get_keys()
        if not keys:
            raise ValueError(
                f"Criterion {c!r} has no key. Set key= when constructing it."
            )
        all_keys.extend(keys)
    seen: set[str] = set()
    for k in all_keys:
        if k in seen:
            raise ValueError(f"Duplicate key: {k!r}")
        seen.add(k)
    return frozenset(all_keys)


def _none_for_keys(node: Any) -> dict[str, None]:
    """Return ``{key: None}`` for every leaf key under *node*."""
    return {k: None for k in node._get_keys()}


# ---------------------------------------------------------------------------
# _ChildState: tracks per-child bookkeeping
# ---------------------------------------------------------------------------


class _ChildState:
    __slots__ = ("child", "decided", "verdict")

    def __init__(self, child: Any) -> None:
        self.child = child
        self.decided: bool = False
        self.verdict: Verdict | None = None

    def observe(
        self, sample: Any, index: int
    ) -> dict[str, IterationResult[Any] | None]:
        result = self.child.observe(sample, index=index)
        if isinstance(result, CompositeResult):
            results = dict(result.results)
            if result.verdict is not Verdict.CONTINUE:
                self.decided = True
                self.verdict = result.verdict
            return results
        # Leaf criterion
        key: str = self.child.key
        if result.verdict is not Verdict.CONTINUE:
            self.decided = True
            self.verdict = result.verdict
        return {key: result}

    def reset(self) -> None:
        self.child.reset()
        self.decided = False
        self.verdict = None


# ---------------------------------------------------------------------------
# AnyOf / AllOf
# ---------------------------------------------------------------------------


class AnyOf(_Combinable, Generic[S]):
    """Composite criterion that stops when **any** child decides.

    Created via the ``|`` operator on keyed criteria::

        strategy = sprt(key="a", ...) | sprt(key="b", ...)
    """

    def __init__(
        self,
        criteria: Sequence[Any],
        *,
        resolve: Callable[[Sequence[Verdict]], Verdict] | None = None,
    ) -> None:
        if not criteria:
            raise ValueError("criteria must not be empty")
        _collect_keys(criteria)
        self._criteria: tuple[Any, ...] = tuple(criteria)
        self._resolve = resolve or _default_resolve
        self._children: list[_ChildState] = [_ChildState(c) for c in self._criteria]
        self._done: bool = False

    def _get_keys(self) -> frozenset[str]:
        return frozenset().union(*(c._get_keys() for c in self._criteria))

    def observe(self, sample: S, *, index: int) -> CompositeResult[S]:
        if self._done:
            raise RuntimeError(
                "Criterion already reached a decision; call reset() first."
            )

        merged: dict[str, IterationResult[S] | None] = {}
        newly_decided: list[Verdict] = []

        for cs in self._children:
            if cs.decided:
                merged.update(_none_for_keys(cs.child))
                continue
            merged.update(cs.observe(sample, index))
            if cs.decided:
                assert cs.verdict is not None
                newly_decided.append(cs.verdict)

        n_total = len(self._get_keys())
        any_accepted = any(
            cs.verdict is Verdict.ACCEPT for cs in self._children if cs.decided
        )
        all_decided = all(cs.decided for cs in self._children)

        if any_accepted or all_decided:
            self._done = True
            # Null out any still-undecided children
            for cs in self._children:
                if not cs.decided:
                    for k in cs.child._get_keys():
                        merged[k] = None
            decided_verdicts = [
                cs.verdict for cs in self._children if cs.verdict is not None
            ]
            verdict = self._resolve(decided_verdicts)
            n_decided = n_total
        else:
            verdict = Verdict.CONTINUE
            n_decided = sum(
                len(cs.child._get_keys()) for cs in self._children if cs.decided
            )

        return CompositeResult(
            value=sample,
            index=index,
            verdict=verdict,
            results=merged,
            n_decided=n_decided,
            n_total=n_total,
        )

    def reset(self) -> None:
        for cs in self._children:
            cs.reset()
        self._done = False


class AllOf(_Combinable, Generic[S]):
    """Composite criterion that stops when **all** children decide.

    Created via the ``&`` operator on keyed criteria::

        strategy = sprt(key="a", ...) & sprt(key="b", ...)
    """

    def __init__(
        self,
        criteria: Sequence[Any],
        *,
        resolve: Callable[[Sequence[Verdict]], Verdict] | None = None,
    ) -> None:
        if not criteria:
            raise ValueError("criteria must not be empty")
        _collect_keys(criteria)
        self._criteria: tuple[Any, ...] = tuple(criteria)
        self._resolve = resolve or _default_resolve
        self._children: list[_ChildState] = [_ChildState(c) for c in self._criteria]
        self._done: bool = False

    def _get_keys(self) -> frozenset[str]:
        return frozenset().union(*(c._get_keys() for c in self._criteria))

    def observe(self, sample: S, *, index: int) -> CompositeResult[S]:
        if self._done:
            raise RuntimeError(
                "Criterion already reached a decision; call reset() first."
            )

        merged: dict[str, IterationResult[S] | None] = {}

        for cs in self._children:
            if cs.decided:
                merged.update(_none_for_keys(cs.child))
                continue
            merged.update(cs.observe(sample, index))

        n_total = len(self._get_keys())
        n_decided = sum(len(cs.child._get_keys()) for cs in self._children if cs.decided)

        if all(cs.decided for cs in self._children):
            self._done = True
            verdicts = [cs.verdict for cs in self._children if cs.verdict is not None]
            verdict = self._resolve(verdicts)
        else:
            verdict = Verdict.CONTINUE

        return CompositeResult(
            value=sample,
            index=index,
            verdict=verdict,
            results=merged,
            n_decided=n_decided,
            n_total=n_total,
        )

    def reset(self) -> None:
        for cs in self._children:
            cs.reset()
        self._done = False
