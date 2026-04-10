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

## Example: roulette fairness test

The `examples/roulette_fairness.py` script tests a fair and a rigged European
roulette using three SPRTs combined with `&` — one per color (red, black, green)
— all observing the same spin sequence. The rigged roulette inflates the green
probability (default 10% vs the fair 2.7%).

```bash
# Single run
python examples/roulette_fairness.py

# 250 independent runs with a subtle 6% green rigging
python examples/roulette_fairness.py --runs 250 --alpha 0.005 --beta 0.05 --max-samples 10000 --p-green-rigged 0.06 --p1-green 0.05
```

The report includes an accuracy summary, a spin-count distribution chart,
and collapsible per-run Wald plots showing the cumulative log-likelihood
ratio path for each color through the accept/reject corridor.

See a live example at [nitro-roulette-sprt.surge.sh](https://nitro-roulette-sprt.surge.sh).

Run `python examples/roulette_fairness.py --help` for all options.

## Example: dice fairness test

The `examples/dice_fairness.py` script tests a fair and a rigged pair of dice
(yellow and violet) using two SPRTs combined with `|` (AnyOf) — one per die.
Each SPRT tests whether P(>=4) is higher than the fair 0.5. The `|` operator
stops as soon as **any** die is flagged as loaded, without waiting for the other.

For the rigged pair, one or both dice are randomly loaded (P(>=4) defaults to
0.65). The test is correct only if the actually-loaded die is the one detected.

```bash
# Single run
python examples/dice_fairness.py

# 250 independent runs
python examples/dice_fairness.py --runs 250
```

The report includes an accuracy summary, a roll-count distribution chart,
and collapsible per-run Wald plots for each die.

See a live example at [nitro-dice-sprt.surge.sh](https://nitro-dice-sprt.surge.sh).

Run `python examples/dice_fairness.py --help` for all options.

## Example: LLM emoji compliance test

The `examples/llm_emoji.py` script tests whether a system prompt successfully
suppresses emoji usage in LLM responses. It uses SPRT to decide with as few
API calls as possible whether the emoji rate matches a compliance threshold
(default 5%) or the unrestricted baseline (default 70%).

Two system prompts are tested as a sanity check: one unrestricted (expected
non-compliant) and one with an explicit no-emoji rule (expected compliant).

```bash
# Single run
python examples/llm_emoji.py

# 10 runs with 4 in parallel
python examples/llm_emoji.py --runs 10 --parallel 4

# Custom thresholds
python examples/llm_emoji.py --p0 0.05 --p1 0.70 --alpha 0.05 --beta 0.10
```

Requires the `google-genai` package and a `GOOGLE_API_KEY` or `GEMINI_API_KEY`
environment variable. The report includes an accuracy summary, an API call
distribution chart, and collapsible per-run Wald plots. Click any data point
to see the actual LLM response.

See a live example at [nitro-llm-emojis.surge.sh](https://nitro-llm-emojis.surge.sh).

Run `python examples/llm_emoji.py --help` for all options.

## License

MIT
