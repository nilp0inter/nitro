#!/usr/bin/env python3
"""Test a fair and a rigged coin using two concurrent SPRTs (heads bias + tails bias).

For each coin, two SPRT instances run in ``zip_longest``: one tests for a bias
toward heads, the other for a bias toward tails.  Both run to completion so
the full trajectory of each test is visible in the output plots.

The experiment can be repeated N times (``--runs``) to observe variability.
The HTML report shows an accuracy summary up front and a tabbed interface
with the Wald plots for each run.
"""

from __future__ import annotations

import argparse
import base64
import html as html_mod
import io
import math
import random
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import zip_longest

from nitro import SPRTResult, SyncSequentialIterator, Verdict, sprt


# ---------------------------------------------------------------------------
# Bernoulli LLR
# ---------------------------------------------------------------------------

def bernoulli_llr(p0: float, p1: float):
    """Log-likelihood ratio function for Bernoulli observations."""
    log_r1 = math.log(p1 / p0)
    log_r0 = math.log((1.0 - p1) / (1.0 - p0))

    def _llr(x: int) -> float:
        return log_r1 if x == 1 else log_r0

    return _llr


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    label: str
    p_coin: float
    total_flips: int
    heads_results: list[SPRTResult[int]]
    tails_results: list[SPRTResult[int]]

    @property
    def ground_truth(self) -> str:
        if self.p_coin > 0.5:
            return f"Rigged toward heads (P(heads) = {self.p_coin})"
        elif self.p_coin < 0.5:
            return f"Rigged toward tails (P(heads) = {self.p_coin})"
        return "Fair coin (P(heads) = 0.5)"

    @property
    def correctly_identified(self) -> bool:
        h = self.heads_results[-1].verdict
        t = self.tails_results[-1].verdict
        if self.p_coin > 0.5:
            return h is Verdict.ACCEPT
        elif self.p_coin < 0.5:
            return t is Verdict.ACCEPT
        else:
            return h is Verdict.REJECT and t is Verdict.REJECT


@dataclass
class RunResult:
    run_index: int
    fair: ExperimentResult
    rigged: ExperimentResult


class SharedCoin:
    """A coin that flips once per step and serves the same result to multiple consumers."""

    def __init__(self, rng: random.Random, p: float) -> None:
        self._rng = rng
        self._p = p
        self._flips: list[int] = []

    def generator(self) -> Callable[[], int]:
        """Return a generate callable that replays shared flips or produces new ones."""
        cursor = 0

        def _generate() -> int:
            nonlocal cursor
            if cursor < len(self._flips):
                value = self._flips[cursor]
            else:
                value = int(self._rng.random() < self._p)
                self._flips.append(value)
            cursor += 1
            return value

        return _generate

    @property
    def total_flips(self) -> int:
        return len(self._flips)


def run_experiment(
    *,
    p_coin: float,
    p1: float,
    alpha: float,
    beta: float,
    max_samples: int,
    seed: int,
    label: str,
) -> ExperimentResult:
    rng = random.Random(seed)
    coin = SharedCoin(rng, p_coin)

    criterion_heads = sprt(
        llr=bernoulli_llr(0.5, p1),
        alpha=alpha,
        beta=beta,
        max_samples=max_samples,
    )
    criterion_tails = sprt(
        llr=bernoulli_llr(0.5, 1.0 - p1),
        alpha=alpha,
        beta=beta,
        max_samples=max_samples,
    )

    heads_iter = SyncSequentialIterator(
        generate=coin.generator(),
        criterion=criterion_heads,
    )
    tails_iter = SyncSequentialIterator(
        generate=coin.generator(),
        criterion=criterion_tails,
    )

    heads_results: list[SPRTResult[int]] = []
    tails_results: list[SPRTResult[int]] = []

    for r_heads, r_tails in zip_longest(heads_iter, tails_iter):
        if r_heads is not None:
            heads_results.append(r_heads)
        if r_tails is not None:
            tails_results.append(r_tails)

    return ExperimentResult(
        label=label,
        p_coin=p_coin,
        total_flips=coin.total_flips,
        heads_results=heads_results,
        tails_results=tails_results,
    )


def run_once(
    *,
    run_index: int,
    p_rigged: float,
    p1: float,
    alpha: float,
    beta: float,
    max_samples: int,
    base_seed: int,
) -> RunResult:
    seed = base_seed + run_index * 1000
    fair = run_experiment(
        p_coin=0.5, p1=p1,
        alpha=alpha, beta=beta,
        max_samples=max_samples, seed=seed,
        label=f"Run {run_index + 1} \u2014 Fair Coin (p = 0.5)",
    )
    rigged = run_experiment(
        p_coin=p_rigged, p1=p1,
        alpha=alpha, beta=beta,
        max_samples=max_samples, seed=seed + 1,
        label=f"Run {run_index + 1} \u2014 Rigged Coin (p = {p_rigged})",
    )
    return RunResult(run_index=run_index, fair=fair, rigged=rigged)


def print_summary(exp: ExperimentResult) -> None:
    h = exp.heads_results[-1]
    t = exp.tails_results[-1]
    ok = "OK" if exp.correctly_identified else "WRONG"
    print(f"  [{ok:>5}] {exp.label}")
    print(f"         Heads-bias: {h.verdict.value:>8}  "
          f"({h.n_observed} samples, LLR={h.cumulative_llr:+.3f})")
    print(f"         Tails-bias: {t.verdict.value:>8}  "
          f"({t.n_observed} samples, LLR={t.cumulative_llr:+.3f})")
    print(f"         Total flips: {exp.total_flips}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_wald_plot(
    ax,
    results: list[SPRTResult[int]],
    title: str,
    *,
    x_max: int | None = None,
) -> None:
    """Draw a classical Wald sequential-analysis plot on *ax*.

    If *x_max* is given the x-axis is extended to that value so that
    side-by-side plots for the same coin share the same scale.
    """
    indices = [r.index for r in results]
    llrs = [r.cumulative_llr for r in results]
    upper = results[0].upper_bound
    lower = results[0].lower_bound

    y_max = max(max(llrs), upper) * 1.3
    y_min = min(min(llrs), lower) * 1.3

    ax.axhspan(upper, y_max, color="#d4edda", alpha=0.6, label="Accept H\u2081")
    ax.axhspan(y_min, lower, color="#f8d7da", alpha=0.6, label="Reject H\u2081")

    ax.axhline(upper, color="#28a745", linewidth=1.5, linestyle="--")
    ax.axhline(lower, color="#dc3545", linewidth=1.5, linestyle="--")

    ax.plot(indices, llrs, marker="x", markersize=5, linewidth=0.8,
            color="#333333", zorder=3)

    ax.set_title(title)
    ax.set_xlabel("Sample number")
    ax.set_ylabel("Cumulative log-likelihood ratio")
    ax.set_ylim(y_min, y_max)
    if x_max is not None:
        ax.set_xlim(-0.5, x_max + 0.5)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    final = results[-1]
    ax.annotate(
        f"{final.verdict.value.upper()} (n={final.n_observed})",
        xy=(indices[-1], llrs[-1]),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#555555"),
    )


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _render_experiment(exp: ExperimentResult) -> str:
    """Render one experiment's Wald plots to an HTML fragment.

    This is a standalone function so it can run in a worker process.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shared_x_max = exp.total_flips - 1
    fig, (ax_h, ax_t) = plt.subplots(1, 2, figsize=(14, 5))
    make_wald_plot(ax_h, exp.heads_results, "Test for Heads Bias",
                   x_max=shared_x_max)
    make_wald_plot(ax_t, exp.tails_results, "Test for Tails Bias",
                   x_max=shared_x_max)
    fig.suptitle(exp.label, fontsize=14, fontweight="bold")
    fig.tight_layout()
    img_data = fig_to_base64(fig)
    plt.close(fig)

    h = exp.heads_results[-1]
    t = exp.tails_results[-1]
    ok_class = "ok" if exp.correctly_identified else "wrong"
    return f"""
      <div class="experiment">
        <img src="data:image/png;base64,{img_data}" alt="{html_mod.escape(exp.label)}">
        <div class="ground-truth">Ground truth: {html_mod.escape(exp.ground_truth)}</div>
        <div class="exp-summary">
          <span>Heads-bias: <b>{h.verdict.value}</b> ({h.n_observed} samples)</span>
          <span>Tails-bias: <b>{t.verdict.value}</b> ({t.n_observed} samples)</span>
          <span class="verdict-tag {ok_class}">{"Correct" if exp.correctly_identified else "Incorrect"}</span>
        </div>
      </div>"""


def generate_html(runs: list[RunResult], output: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(runs)
    fair_correct = sum(1 for r in runs if r.fair.correctly_identified)
    rigged_correct = sum(1 for r in runs if r.rigged.correctly_identified)

    # --- Flip-count distribution chart ---
    fair_flips = sorted(r.fair.total_flips for r in runs)
    rigged_flips = sorted(r.rigged.total_flips for r in runs)

    def percentile(data: list[int], p: float) -> float:
        k = (len(data) - 1) * p / 100.0
        f = int(k)
        c = f + 1 if f + 1 < len(data) else f
        return data[f] + (k - f) * (data[c] - data[f])

    def stats_text(data: list[int]) -> str:
        if len(data) < 2:
            return f"n=1, flips={data[0]}"
        return (f"median={percentile(data, 50):.0f}, "
                f"p25={percentile(data, 25):.0f}, "
                f"p75={percentile(data, 75):.0f}, "
                f"min={data[0]}, max={data[-1]}")

    if n > 1:
        fig_dist, axes_dist = plt.subplots(1, 2, figsize=(14, 4))

        for ax, flips, title, color in [
            (axes_dist[0], fair_flips, "Fair Coin", "#4a90d9"),
            (axes_dist[1], rigged_flips, "Rigged Coin", "#d94a4a"),
        ]:
            bp = ax.boxplot(flips, vert=False, widths=0.5,
                            patch_artist=True,
                            boxprops=dict(facecolor=color, alpha=0.3),
                            medianprops=dict(color=color, linewidth=2),
                            flierprops=dict(marker="x", markersize=5))
            ax.scatter(flips, [1] * len(flips), color=color, alpha=0.5,
                       zorder=3, s=20, marker="o")
            ax.set_xlabel("Total flips")
            ax.set_title(f"{title} — {stats_text(flips)}", fontsize=10)
            ax.set_yticks([])
            ax.grid(True, axis="x", alpha=0.3)

            # Percentile markers
            for p, ls in [(25, ":"), (50, "-"), (75, ":")]:
                val = percentile(flips, p)
                ax.axvline(val, color=color, linestyle=ls, alpha=0.5, linewidth=1)

        fig_dist.suptitle("Flip Count Distribution Across Runs",
                          fontsize=13, fontweight="bold")
        fig_dist.tight_layout()
        dist_img = fig_to_base64(fig_dist)
        plt.close(fig_dist)
        dist_section = (f'<div class="dist-chart">'
                        f'<img src="data:image/png;base64,{dist_img}" '
                        f'alt="Flip count distribution"></div>')
    else:
        dist_section = ""

    # --- Render all experiment plots in parallel ---
    all_experiments = []
    for run in runs:
        all_experiments.append((run.run_index, "fair", run.fair))
        all_experiments.append((run.run_index, "rigged", run.rigged))

    with ProcessPoolExecutor() as pool:
        rendered = dict(zip(
            [(idx, kind) for idx, kind, _ in all_experiments],
            pool.map(_render_experiment, [exp for _, _, exp in all_experiments]),
        ))

    # --- Build collapsible run entries ---
    run_entries: list[str] = []

    for run in runs:
        idx = run.run_index
        fair_ok = "ok" if run.fair.correctly_identified else "wrong"
        rigged_ok = "ok" if run.rigged.correctly_identified else "wrong"
        fh = run.fair.heads_results[-1]
        ft = run.fair.tails_results[-1]
        rh = run.rigged.heads_results[-1]
        rt = run.rigged.tails_results[-1]

        run_entries.append(f"""
    <details class="run-entry">
      <summary>
        <span class="run-title">Run {idx + 1}</span>
        <span class="run-badges">
          <span class="badge {fair_ok}">Fair: {fh.verdict.value}/{ft.verdict.value}</span>
          <span class="badge {rigged_ok}">Rigged: {rh.verdict.value}/{rt.verdict.value}</span>
        </span>
      </summary>
      <div class="run-body">{rendered[(idx, "fair")]}{rendered[(idx, "rigged")]}</div>
    </details>""")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Coin Fairness SPRT Results</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 1000px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
  h1 {{ text-align: center; }}

  /* Summary cards */
  .summary-bar {{ display: flex; gap: 1.5rem; justify-content: center; margin: 1.5rem 0 2rem; }}
  .card {{ background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 6px; padding: 1rem 1.5rem; text-align: center; min-width: 200px; }}
  .card .number {{ font-size: 2rem; font-weight: bold; }}
  .card .number.ok {{ color: #28a745; }}
  .card .number.wrong {{ color: #dc3545; }}

  /* Collapsible runs */
  .run-entry {{ border: 1px solid #dee2e6; border-radius: 6px; margin-bottom: 0.5rem; }}
  .run-entry summary {{ display: flex; align-items: center; gap: 0.75rem; padding: 0.6rem 1rem; cursor: pointer;
                        background: #f8f9fa; border-radius: 6px; user-select: none; list-style: none; }}
  .run-entry summary::-webkit-details-marker {{ display: none; }}
  .run-entry summary::before {{ content: "\u25b6"; font-size: 0.7rem; color: #888; transition: transform 0.15s; }}
  .run-entry[open] summary::before {{ transform: rotate(90deg); }}
  .run-entry[open] summary {{ border-radius: 6px 6px 0 0; border-bottom: 1px solid #dee2e6; }}
  .run-title {{ font-weight: bold; }}
  .run-badges {{ display: flex; gap: 0.5rem; margin-left: auto; }}
  .badge {{ padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: 600; }}
  .badge.ok {{ background: #d4edda; color: #155724; }}
  .badge.wrong {{ background: #f8d7da; color: #721c24; }}
  .run-body {{ padding: 1rem; }}

  /* Experiments */
  .experiment {{ margin: 1rem 0; text-align: center; }}
  .experiment img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }}
  .ground-truth {{ margin-top: 0.5rem; font-weight: bold; color: #333; }}
  .exp-summary {{ display: flex; gap: 1.5rem; justify-content: center; align-items: center; margin-top: 0.5rem; color: #555; }}
  .verdict-tag {{ padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 0.85rem; }}
  .verdict-tag.ok {{ background: #d4edda; color: #155724; }}
  .verdict-tag.wrong {{ background: #f8d7da; color: #721c24; }}

  /* Distribution chart */
  .dist-chart {{ text-align: center; margin: 0 0 2rem; }}
  .dist-chart img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }}
</style>
</head>
<body>
<h1>Coin Fairness &mdash; Sequential Probability Ratio Test</h1>

<div class="summary-bar">
  <div class="card">
    <div>Fair coin</div>
    <div class="number {"ok" if fair_correct == n else "wrong"}">{fair_correct}/{n}</div>
    <div>correctly identified</div>
  </div>
  <div class="card">
    <div>Rigged coin</div>
    <div class="number {"ok" if rigged_correct == n else "wrong"}">{rigged_correct}/{n}</div>
    <div>correctly identified</div>
  </div>
  <div class="card">
    <div>Overall</div>
    <div class="number {"ok" if fair_correct + rigged_correct == 2 * n else "wrong"}">{fair_correct + rigged_correct}/{2 * n}</div>
    <div>correct</div>
  </div>
</div>

{dist_section}
{"".join(run_entries)}
</body>
</html>"""

    with open(output, "w") as f:
        f.write(page)
    print(f"\nReport written to {output}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test a fair and a rigged coin with dual SPRT.",
    )
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Type I error rate (default: 0.05)")
    parser.add_argument("--beta", type=float, default=0.10,
                        help="Type II error rate (default: 0.10)")
    parser.add_argument("--p-rigged", type=float, default=0.7,
                        help="True P(heads) for the rigged coin (default: 0.7)")
    parser.add_argument("--p1", type=float, default=0.65,
                        help="Alternative hypothesis probability (default: 0.65)")
    parser.add_argument("--max-samples", type=int, default=500,
                        help="Hard cap on samples per SPRT (default: 500)")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed (default: 42)")
    parser.add_argument("--runs", "-n", type=int, default=1,
                        help="Number of independent runs (default: 1)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Disable HTML report generation")
    parser.add_argument("--output", default="result.html",
                        help="Output HTML path (default: result.html)")
    args = parser.parse_args()

    runs: list[RunResult] = []
    for i in range(args.runs):
        run = run_once(
            run_index=i,
            p_rigged=args.p_rigged, p1=args.p1,
            alpha=args.alpha, beta=args.beta,
            max_samples=args.max_samples, base_seed=args.seed,
        )
        runs.append(run)

    # --- Console output ---
    fair_correct = sum(1 for r in runs if r.fair.correctly_identified)
    rigged_correct = sum(1 for r in runs if r.rigged.correctly_identified)
    total = len(runs)

    print(f"\n{'=' * 60}")
    print(f"  Summary: {fair_correct + rigged_correct}/{2 * total} correct "
          f"(fair {fair_correct}/{total}, rigged {rigged_correct}/{total})")
    print(f"{'=' * 60}")

    for run in runs:
        print(f"\n--- Run {run.run_index + 1} ---")
        print_summary(run.fair)
        print_summary(run.rigged)

    if not args.no_plot:
        generate_html(runs, args.output)


if __name__ == "__main__":
    main()
