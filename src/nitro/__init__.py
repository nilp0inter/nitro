"""Nitro — sequential analysis iterators for Python."""

from nitro._criterion import StoppingCriterion
from nitro._iterator_async import AsyncSequentialIterator
from nitro._iterator_sync import SyncSequentialIterator
from nitro._types import IterationResult, Verdict
from nitro.algorithms.sprt import SPRT, SPRTResult, sprt

__all__ = [
    "AsyncSequentialIterator",
    "IterationResult",
    "SPRT",
    "SPRTResult",
    "StoppingCriterion",
    "SyncSequentialIterator",
    "Verdict",
    "sprt",
]
