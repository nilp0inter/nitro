# Nitro

Sequential analysis iterators for Python.

Nitro lets you run a sampling loop — sync or async — that automatically stops
when a statistical stopping criterion (e.g. SPRT) says there is enough evidence
to make a decision.

## Installation

```bash
pip install nitro
```

For development:

```bash
pip install -e ".[dev]"
```

## Quick start

### Synchronous

```python
import random
import math
from nitro import SyncSequentialIterator, sprt, Verdict

# Bernoulli log-likelihood ratio: testing p0=0.3 vs p1=0.6
def bernoulli_llr(x: int) -> float:
    return math.log(0.6 / 0.3) if x == 1 else math.log(0.4 / 0.7)

criterion = sprt(llr=bernoulli_llr, alpha=0.05, beta=0.10)
rng = random.Random(42)

for sample in SyncSequentialIterator(lambda: int(rng.random() < 0.6), criterion):
    print(f"#{sample.index}: value={sample.value}, verdict={sample.verdict.value}")
```

### Asynchronous (with parallel sampling)

```python
import asyncio
from nitro import AsyncSequentialIterator, sprt

criterion = sprt(llr=bernoulli_llr, alpha=0.05, beta=0.10)

async def generate():
    # Your async sampling logic here
    ...

async def main():
    async for sample in AsyncSequentialIterator(generate, criterion, concurrency=4):
        print(sample)

asyncio.run(main())
```

## API

| Symbol | Description |
|---|---|
| `Verdict` | Enum: `CONTINUE`, `ACCEPT`, `REJECT` |
| `Sample[S]` | Dataclass with `value: S`, `index: int`, `verdict: Verdict` |
| `StoppingCriterion[S]` | Protocol requiring `observe(sample) -> Verdict` and `reset()` |
| `SPRT[S]` | Sequential Probability Ratio Test implementation |
| `sprt(...)` | Factory for creating a configured `SPRT` |
| `SyncSequentialIterator[S]` | Sync iterator: `for sample in iterator: ...` |
| `AsyncSequentialIterator[S]` | Async iterator with configurable `concurrency` |

## Custom stopping criteria

Implement the `StoppingCriterion` protocol:

```python
from nitro import Verdict

class MyRule:
    def observe(self, sample):
        # Return Verdict.CONTINUE, Verdict.ACCEPT, or Verdict.REJECT
        ...

    def reset(self):
        # Clear internal state for reuse
        ...
```

## Example: coin fairness test

The `examples/coin_fairness.py` script tests a fair coin and a rigged coin
using two SPRTs in parallel — one for heads bias, one for tails bias — both
observing the same flip sequence. It produces an HTML report with classical
Wald sequential-analysis plots.

```bash
# Single run
python examples/coin_fairness.py

# 50 independent runs with custom parameters
python examples/coin_fairness.py --runs 50 --p-rigged 0.6 --alpha 0.05 --beta 0.10
```

The report includes an accuracy summary, a flip-count distribution chart,
and collapsible per-run Wald plots showing the cumulative log-likelihood
ratio path through the accept/reject corridor.

See a live example at [nitro-coin-sprt.surge.sh](https://nitro-coin-sprt.surge.sh).

Run `python examples/coin_fairness.py --help` for all options.

## License

MIT
