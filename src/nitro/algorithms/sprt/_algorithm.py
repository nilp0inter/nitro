from __future__ import annotations

import math
from typing import Callable, Generic, TypeVar

from nitro._composite import _Combinable
from nitro._types import Verdict
from nitro.algorithms.sprt._result import SPRTResult

S = TypeVar("S")


class SPRT(_Combinable, Generic[S]):
    """Sequential Probability Ratio Test.

    Parameters
    ----------
    llr:
        Callable that returns the log-likelihood ratio for a single observation.
    alpha:
        Type I error rate (false positive). Must be in (0, 1).
    beta:
        Type II error rate (false negative). Must be in (0, 1).
    max_samples:
        Optional hard cap on the number of observations. When reached without
        a decision the test conservatively returns ``REJECT``.
    """

    def __init__(
        self,
        *,
        llr: Callable[[S], float],
        alpha: float = 0.05,
        beta: float = 0.10,
        max_samples: int | None = None,
        key: str | None = None,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must be in (0, 1), got {beta}")
        if max_samples is not None and max_samples < 1:
            raise ValueError(f"max_samples must be >= 1, got {max_samples}")

        self._llr = llr
        self._alpha = alpha
        self._beta = beta
        self._max_samples = max_samples
        self._key = key

        # Wald boundaries
        self._lower: float = math.log(beta / (1.0 - alpha))
        self._upper: float = math.log((1.0 - beta) / alpha)

        self._cumulative_llr: float = 0.0
        self._n: int = 0
        self._decided: bool = False

    # -- read-only properties --------------------------------------------------

    @property
    def lower_bound(self) -> float:
        return self._lower

    @property
    def upper_bound(self) -> float:
        return self._upper

    @property
    def cumulative_llr(self) -> float:
        return self._cumulative_llr

    @property
    def n_observed(self) -> int:
        return self._n

    @property
    def key(self) -> str | None:
        return self._key

    def _get_keys(self) -> frozenset[str]:
        if self._key is None:
            return frozenset()
        return frozenset({self._key})

    # -- protocol methods ------------------------------------------------------

    def observe(self, sample: S, *, index: int) -> SPRTResult[S]:
        if self._decided:
            raise RuntimeError(
                "Criterion already reached a decision; call reset() first."
            )

        self._n += 1
        self._cumulative_llr += self._llr(sample)

        if self._cumulative_llr >= self._upper:
            self._decided = True
            verdict = Verdict.ACCEPT
        elif self._cumulative_llr <= self._lower:
            self._decided = True
            verdict = Verdict.REJECT
        elif self._max_samples is not None and self._n >= self._max_samples:
            self._decided = True
            verdict = Verdict.REJECT
        else:
            verdict = Verdict.CONTINUE

        return SPRTResult(
            value=sample,
            index=index,
            verdict=verdict,
            cumulative_llr=self._cumulative_llr,
            lower_bound=self._lower,
            upper_bound=self._upper,
            n_observed=self._n,
        )

    def reset(self) -> None:
        self._cumulative_llr = 0.0
        self._n = 0
        self._decided = False


def sprt(
    *,
    llr: Callable[[S], float],
    alpha: float = 0.05,
    beta: float = 0.10,
    max_samples: int | None = None,
    key: str | None = None,
) -> SPRT[S]:
    """Factory that returns a configured :class:`SPRT` criterion."""
    return SPRT(llr=llr, alpha=alpha, beta=beta, max_samples=max_samples, key=key)
