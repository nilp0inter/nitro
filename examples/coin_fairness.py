#!/usr/bin/env python3
"""Test a fair and a rigged coin using two concurrent SPRTs (heads bias + tails bias).

For each coin, two SPRT instances run in ``zip_longest``: one tests for a bias
toward heads, the other for a bias toward tails.  Both run to completion so
the full trajectory of each test is visible in the output plots.

The experiment can be repeated N times (``--runs``) to observe variability.
The HTML report embeds all results as JSON and renders charts client-side
with Plotly.js (loaded from CDN).
"""

from __future__ import annotations

import argparse
import html as html_mod
import json
import math
import random
import sys
from collections.abc import Callable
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

    def to_dict(self) -> dict:
        def series(results: list[SPRTResult[int]]) -> dict:
            return {
                "indices": [r.index for r in results],
                "llrs": [r.cumulative_llr for r in results],
                "upper": results[0].upper_bound,
                "lower": results[0].lower_bound,
                "verdict": results[-1].verdict.value,
                "n_observed": results[-1].n_observed,
            }
        return {
            "label": self.label,
            "p_coin": self.p_coin,
            "total_flips": self.total_flips,
            "ground_truth": self.ground_truth,
            "correct": self.correctly_identified,
            "heads": series(self.heads_results),
            "tails": series(self.tails_results),
        }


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
# HTML generation
# ---------------------------------------------------------------------------

def generate_html(runs: list[RunResult], output: str, argv: list[str]) -> None:
    data = {
        "argv": " ".join(argv),
        "runs": [
            {
                "index": r.run_index,
                "fair": r.fair.to_dict(),
                "rigged": r.rigged.to_dict(),
            }
            for r in runs
        ],
    }

    page = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Coin Fairness SPRT Results</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { font-family: system-ui, sans-serif; max-width: 1000px; margin: 2rem auto; padding: 0 1rem; color: #222; }
  h1 { text-align: center; }

  .params { background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 6px; padding: 0.6rem 1rem;
             margin-bottom: 1.5rem; font-family: monospace; font-size: 0.85rem; color: #555;
             overflow-x: auto; white-space: nowrap; }

  .summary-bar { display: flex; gap: 1.5rem; justify-content: center; margin: 1.5rem 0 2rem; }
  .card { background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 6px; padding: 1rem 1.5rem; text-align: center; min-width: 200px; }
  .card .number { font-size: 2rem; font-weight: bold; }
  .card .number.ok { color: #28a745; }
  .card .number.wrong { color: #dc3545; }

  .run-entry { border: 1px solid #dee2e6; border-radius: 6px; margin-bottom: 0.5rem; }
  .run-entry summary { display: flex; align-items: center; gap: 0.75rem; padding: 0.6rem 1rem; cursor: pointer;
                        background: #f8f9fa; border-radius: 6px; user-select: none; list-style: none; }
  .run-entry summary::-webkit-details-marker { display: none; }
  .run-entry summary::before { content: "\\25b6"; font-size: 0.7rem; color: #888; transition: transform 0.15s; }
  .run-entry[open] summary::before { transform: rotate(90deg); }
  .run-entry[open] summary { border-radius: 6px 6px 0 0; border-bottom: 1px solid #dee2e6; }
  .run-title { font-weight: bold; }
  .run-badges { display: flex; gap: 0.5rem; margin-left: auto; }
  .badge { padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: 600; }
  .badge.ok { background: #d4edda; color: #155724; }
  .badge.wrong { background: #f8d7da; color: #721c24; }
  .run-body { padding: 1rem; }

  .experiment { margin: 1rem 0; text-align: center; }
  .plot-row { display: flex; gap: 1rem; }
  .plot-row > div { flex: 1; }
  .ground-truth { margin-top: 0.5rem; font-weight: bold; color: #333; }
  .exp-summary { display: flex; gap: 1.5rem; justify-content: center; align-items: center; margin-top: 0.5rem; color: #555; }
  .verdict-tag { padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 0.85rem; }
  .verdict-tag.ok { background: #d4edda; color: #155724; }
  .verdict-tag.wrong { background: #f8d7da; color: #721c24; }

  #dist-chart { margin-bottom: 2rem; }
</style>
</head>
<body>
<h1>Coin Fairness &mdash; Sequential Probability Ratio Test</h1>
<div class="params" id="params"></div>
<div class="summary-bar" id="summary-bar"></div>
<div id="dist-chart"></div>
<div id="runs"></div>

<script>
const DATA = """ + json.dumps(data) + """;

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

function waldPlot(divId, series, title, xMax) {
  const upper = series.upper, lower = series.lower;
  const yVals = series.llrs;
  const yMax = Math.max(Math.max(...yVals), upper) * 1.3;
  const yMin = Math.min(Math.min(...yVals), lower) * 1.3;

  const traces = [
    // Accept region
    { x: [-0.5, xMax + 0.5, xMax + 0.5, -0.5], y: [upper, upper, yMax, yMax],
      fill: "toself", fillcolor: "rgba(212,237,218,0.6)", line: {width: 0},
      name: "Accept H\\u2081", showlegend: true, hoverinfo: "skip" },
    // Reject region
    { x: [-0.5, xMax + 0.5, xMax + 0.5, -0.5], y: [lower, lower, yMin, yMin],
      fill: "toself", fillcolor: "rgba(248,215,218,0.6)", line: {width: 0},
      name: "Reject H\\u2081", showlegend: true, hoverinfo: "skip" },
    // Upper boundary
    { x: [-0.5, xMax + 0.5], y: [upper, upper],
      mode: "lines", line: {color: "#28a745", width: 1.5, dash: "dash"},
      showlegend: false, hoverinfo: "skip" },
    // Lower boundary
    { x: [-0.5, xMax + 0.5], y: [lower, lower],
      mode: "lines", line: {color: "#dc3545", width: 1.5, dash: "dash"},
      showlegend: false, hoverinfo: "skip" },
    // LLR path
    { x: series.indices, y: yVals,
      mode: "lines+markers", marker: {symbol: "x", size: 5, color: "#333"},
      line: {color: "#333", width: 0.8},
      name: "Cumulative LLR", showlegend: false,
      hovertemplate: "Sample %{x}<br>LLR: %{y:.3f}<extra></extra>" },
  ];

  const layout = {
    title: {text: title, font: {size: 13}},
    xaxis: {title: "Sample number", range: [-0.5, xMax + 0.5]},
    yaxis: {title: "Cumulative log-likelihood ratio", range: [yMin, yMax]},
    margin: {t: 40, b: 50, l: 60, r: 20},
    legend: {x: 0.01, y: 0.99, bgcolor: "rgba(255,255,255,0.7)", font: {size: 10}},
    annotations: [{
      x: series.indices[series.indices.length - 1],
      y: yVals[yVals.length - 1],
      text: series.verdict.toUpperCase() + " (n=" + series.n_observed + ")",
      showarrow: true, arrowhead: 2, arrowcolor: "#555",
      font: {size: 10, weight: "bold"},
      ax: 30, ay: -25,
    }],
  };

  Plotly.newPlot(divId, traces, layout, {responsive: true, displayModeBar: false});
}

// --- Summary ---
document.getElementById("params").textContent = "$ " + DATA.argv;

const n = DATA.runs.length;
const fairOk = DATA.runs.filter(r => r.fair.correct).length;
const riggedOk = DATA.runs.filter(r => r.rigged.correct).length;
const totalOk = fairOk + riggedOk;

function cardClass(ok, total) { return ok === total ? "ok" : "wrong"; }

document.getElementById("summary-bar").innerHTML =
  `<div class="card"><div>Fair coin</div><div class="number ${cardClass(fairOk, n)}">${fairOk}/${n}</div><div>correctly identified</div></div>` +
  `<div class="card"><div>Rigged coin</div><div class="number ${cardClass(riggedOk, n)}">${riggedOk}/${n}</div><div>correctly identified</div></div>` +
  `<div class="card"><div>Overall</div><div class="number ${cardClass(totalOk, 2*n)}">${totalOk}/${2*n}</div><div>correct</div></div>`;

// --- Distribution chart ---
if (n > 1) {
  const fairFlips = DATA.runs.map(r => r.fair.total_flips).sort((a, b) => a - b);
  const riggedFlips = DATA.runs.map(r => r.rigged.total_flips).sort((a, b) => a - b);

  function percentile(data, p) {
    const k = (data.length - 1) * p / 100;
    const f = Math.floor(k);
    const c = Math.min(f + 1, data.length - 1);
    return data[f] + (k - f) * (data[c] - data[f]);
  }

  const traces = [
    { x: fairFlips, type: "box", name: "Fair Coin",
      marker: {color: "#4a90d9"}, boxpoints: "all", jitter: 0.4, pointpos: 0,
      boxmean: false, hoverinfo: "x" },
    { x: riggedFlips, type: "box", name: "Rigged Coin",
      marker: {color: "#d94a4a"}, boxpoints: "all", jitter: 0.4, pointpos: 0,
      boxmean: false, hoverinfo: "x" },
  ];

  const shapes = [];
  [{data: fairFlips, color: "#4a90d9", yi: 0}, {data: riggedFlips, color: "#d94a4a", yi: 1}].forEach(s => {
    [25, 50, 75].forEach(p => {
      const val = percentile(s.data, p);
      shapes.push({
        type: "line", x0: val, x1: val, y0: s.yi - 0.4, y1: s.yi + 0.4,
        line: {color: s.color, width: p === 50 ? 2 : 1, dash: p === 50 ? "solid" : "dot"},
        xref: "x", yref: "y",
      });
    });
  });

  function statsAnnotation(label, data, y) {
    return {
      x: 0, y: y, xref: "paper", yref: "y", xanchor: "left",
      text: "<b>" + label + "</b>: median " + percentile(data, 50).toFixed(0) +
        ", p25 " + percentile(data, 25).toFixed(0) +
        ", p75 " + percentile(data, 75).toFixed(0) +
        ", min " + data[0] + ", max " + data[data.length - 1],
      showarrow: false, font: {size: 10, color: "#555"},
    };
  }

  Plotly.newPlot("dist-chart", traces, {
    title: {text: "Flip Count Distribution Across Runs", font: {size: 14}},
    xaxis: {title: "Total flips"},
    margin: {t: 40, b: 50, l: 20, r: 20},
    height: 300,
    showlegend: true,
    legend: {orientation: "h", y: -0.25, font: {size: 10}},
    shapes: shapes,
    annotations: [
      statsAnnotation("Fair", fairFlips, 0.45),
      statsAnnotation("Rigged", riggedFlips, 1.45),
    ],
  }, {responsive: true, displayModeBar: false});
}

// --- Run entries ---
const runsDiv = document.getElementById("runs");

DATA.runs.forEach(run => {
  const idx = run.index;
  const fairBadge = run.fair.correct ? "ok" : "wrong";
  const riggedBadge = run.rigged.correct ? "ok" : "wrong";

  const details = document.createElement("details");
  details.className = "run-entry";

  const summary = document.createElement("summary");
  summary.innerHTML =
    `<span class="run-title">Run ${idx + 1}</span>` +
    `<span class="run-badges">` +
    `<span class="badge ${fairBadge}">Fair: ${run.fair.heads.verdict}/${run.fair.tails.verdict}</span>` +
    `<span class="badge ${riggedBadge}">Rigged: ${run.rigged.heads.verdict}/${run.rigged.tails.verdict}</span>` +
    `</span>`;
  details.appendChild(summary);

  const body = document.createElement("div");
  body.className = "run-body";

  [run.fair, run.rigged].forEach((exp, ei) => {
    const expDiv = document.createElement("div");
    expDiv.className = "experiment";

    const row = document.createElement("div");
    row.className = "plot-row";
    const hDiv = document.createElement("div");
    hDiv.id = `wald-${idx}-${ei}-h`;
    const tDiv = document.createElement("div");
    tDiv.id = `wald-${idx}-${ei}-t`;
    row.appendChild(hDiv);
    row.appendChild(tDiv);
    expDiv.appendChild(row);

    const okClass = exp.correct ? "ok" : "wrong";
    expDiv.innerHTML += `<div class="ground-truth">Ground truth: ${escapeHtml(exp.ground_truth)}</div>` +
      `<div class="exp-summary">` +
      `<span>Heads-bias: <b>${exp.heads.verdict}</b> (${exp.heads.n_observed} samples)</span>` +
      `<span>Tails-bias: <b>${exp.tails.verdict}</b> (${exp.tails.n_observed} samples)</span>` +
      `<span class="verdict-tag ${okClass}">${exp.correct ? "Correct" : "Incorrect"}</span>` +
      `</div>`;

    body.appendChild(expDiv);
  });

  details.appendChild(body);
  runsDiv.appendChild(details);

  // Render plots lazily when the details element is opened
  let rendered = false;
  details.addEventListener("toggle", () => {
    if (details.open && !rendered) {
      rendered = true;
      [run.fair, run.rigged].forEach((exp, ei) => {
        const xMax = exp.total_flips - 1;
        waldPlot(`wald-${idx}-${ei}-h`, exp.heads, "Test for Heads Bias", xMax);
        waldPlot(`wald-${idx}-${ei}-t`, exp.tails, "Test for Tails Bias", xMax);
      });
    }
  });
});
</script>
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
        generate_html(runs, args.output, sys.argv)


if __name__ == "__main__":
    main()
