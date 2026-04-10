#!/usr/bin/env python3
"""Test a fair and a rigged roulette using three concurrent SPRTs (red, black, green).

For each roulette, three SPRT instances are combined with ``&`` so all run to
completion on the same spin stream.  Each SPRT tests whether one color is
over-represented relative to the fair European roulette probabilities.

European roulette: 18 red / 18 black / 1 green (0) out of 37 slots.
"""

from __future__ import annotations

import argparse
import enum
import json
import math
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass

from nitro import CompositeResult, SPRTResult, SyncSequentialIterator, Verdict, sprt


# ---------------------------------------------------------------------------
# Roulette model
# ---------------------------------------------------------------------------

P_RED_FAIR = 18 / 37
P_BLACK_FAIR = 18 / 37
P_GREEN_FAIR = 1 / 37


class Color(enum.Enum):
    RED = "red"
    BLACK = "black"
    GREEN = "green"


def spin_roulette(rng: random.Random, p_red: float, p_black: float) -> Color:
    """Return a random color according to the given distribution."""
    r = rng.random()
    if r < p_red:
        return Color.RED
    elif r < p_red + p_black:
        return Color.BLACK
    return Color.GREEN


def color_llr(color: Color, p0: float, p1: float) -> Callable[[Color], float]:
    """Bernoulli LLR: does *color* appear more often than *p0*?"""
    log_hit = math.log(p1 / p0)
    log_miss = math.log((1.0 - p1) / (1.0 - p0))

    def _llr(spin: Color) -> float:
        return log_hit if spin is color else log_miss

    return _llr


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------


@dataclass
class ExperimentResult:
    label: str
    p_red: float
    p_black: float
    p_green: float
    total_spins: int
    red_results: list[SPRTResult[Color]]
    black_results: list[SPRTResult[Color]]
    green_results: list[SPRTResult[Color]]

    @property
    def ground_truth(self) -> str:
        if abs(self.p_green - P_GREEN_FAIR) < 0.001:
            return (
                f"Fair roulette (R={self.p_red:.1%}, "
                f"B={self.p_black:.1%}, G={self.p_green:.1%})"
            )
        return (
            f"Rigged roulette (R={self.p_red:.1%}, "
            f"B={self.p_black:.1%}, G={self.p_green:.1%})"
        )

    @property
    def correctly_identified(self) -> bool:
        r = self.red_results[-1].verdict
        b = self.black_results[-1].verdict
        g = self.green_results[-1].verdict
        if abs(self.p_green - P_GREEN_FAIR) < 0.001:
            # Fair: all three should reject
            return (
                r is Verdict.REJECT
                and b is Verdict.REJECT
                and g is Verdict.REJECT
            )
        # Rigged (green inflated): green should accept
        return g is Verdict.ACCEPT

    def _series(self, results: list[SPRTResult[Color]]) -> dict:
        return {
            "indices": [r.index for r in results],
            "llrs": [r.cumulative_llr for r in results],
            "upper": results[0].upper_bound,
            "lower": results[0].lower_bound,
            "verdict": results[-1].verdict.value,
            "n_observed": results[-1].n_observed,
        }

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "p_red": self.p_red,
            "p_black": self.p_black,
            "p_green": self.p_green,
            "total_spins": self.total_spins,
            "ground_truth": self.ground_truth,
            "correct": self.correctly_identified,
            "red": self._series(self.red_results),
            "black": self._series(self.black_results),
            "green": self._series(self.green_results),
        }


@dataclass
class RunResult:
    run_index: int
    fair: ExperimentResult
    rigged: ExperimentResult


def run_experiment(
    *,
    p_red: float,
    p_black: float,
    p1_color: float,
    p1_green: float,
    alpha: float,
    beta: float,
    max_samples: int,
    seed: int,
    label: str,
) -> ExperimentResult:
    rng = random.Random(seed)
    p_green = 1.0 - p_red - p_black

    strategy = (
        sprt(
            key="red",
            llr=color_llr(Color.RED, P_RED_FAIR, p1_color),
            alpha=alpha,
            beta=beta,
            max_samples=max_samples,
        )
        & sprt(
            key="black",
            llr=color_llr(Color.BLACK, P_BLACK_FAIR, p1_color),
            alpha=alpha,
            beta=beta,
            max_samples=max_samples,
        )
        & sprt(
            key="green",
            llr=color_llr(Color.GREEN, P_GREEN_FAIR, p1_green),
            alpha=alpha,
            beta=beta,
            max_samples=max_samples,
        )
    )

    it = SyncSequentialIterator(
        generate=lambda: spin_roulette(rng, p_red, p_black),
        criterion=strategy,
    )

    red_results: list[SPRTResult[Color]] = []
    black_results: list[SPRTResult[Color]] = []
    green_results: list[SPRTResult[Color]] = []

    for result in it:
        r_red = result.results["red"]
        r_black = result.results["black"]
        r_green = result.results["green"]
        if r_red is not None:
            red_results.append(r_red)  # type: ignore[arg-type]
        if r_black is not None:
            black_results.append(r_black)  # type: ignore[arg-type]
        if r_green is not None:
            green_results.append(r_green)  # type: ignore[arg-type]

    return ExperimentResult(
        label=label,
        p_red=p_red,
        p_black=p_black,
        p_green=p_green,
        total_spins=max(len(red_results), len(black_results), len(green_results)),
        red_results=red_results,
        black_results=black_results,
        green_results=green_results,
    )


def run_once(
    *,
    run_index: int,
    p_green_rigged: float,
    p1_color: float,
    p1_green: float,
    alpha: float,
    beta: float,
    max_samples: int,
    base_seed: int,
) -> RunResult:
    seed = base_seed + run_index * 1000
    p_remaining = (1.0 - p_green_rigged) / 2.0

    fair = run_experiment(
        p_red=P_RED_FAIR,
        p_black=P_BLACK_FAIR,
        p1_color=p1_color,
        p1_green=p1_green,
        alpha=alpha,
        beta=beta,
        max_samples=max_samples,
        seed=seed,
        label=f"Run {run_index + 1} \u2014 Fair Roulette",
    )
    rigged = run_experiment(
        p_red=p_remaining,
        p_black=p_remaining,
        p1_color=p1_color,
        p1_green=p1_green,
        alpha=alpha,
        beta=beta,
        max_samples=max_samples,
        seed=seed + 1,
        label=f"Run {run_index + 1} \u2014 Rigged Roulette (green={p_green_rigged:.0%})",
    )
    return RunResult(run_index=run_index, fair=fair, rigged=rigged)


def print_summary(exp: ExperimentResult) -> None:
    r = exp.red_results[-1]
    b = exp.black_results[-1]
    g = exp.green_results[-1]
    ok = "OK" if exp.correctly_identified else "WRONG"
    print(f"  [{ok:>5}] {exp.label}")
    print(
        f"         Red:   {r.verdict.value:>8}  "
        f"({r.n_observed} samples, LLR={r.cumulative_llr:+.3f})"
    )
    print(
        f"         Black: {b.verdict.value:>8}  "
        f"({b.n_observed} samples, LLR={b.cumulative_llr:+.3f})"
    )
    print(
        f"         Green: {g.verdict.value:>8}  "
        f"({g.n_observed} samples, LLR={g.cumulative_llr:+.3f})"
    )
    print(f"         Total spins: {exp.total_spins}")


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

    page = (
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Roulette Fairness SPRT Results</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { font-family: system-ui, sans-serif; max-width: 1200px; margin: 2rem auto; padding: 0 1rem; color: #222; }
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
  .exp-summary { display: flex; gap: 1.5rem; justify-content: center; align-items: center; margin-top: 0.5rem; color: #555; flex-wrap: wrap; }
  .verdict-tag { padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 0.85rem; }
  .verdict-tag.ok { background: #d4edda; color: #155724; }
  .verdict-tag.wrong { background: #f8d7da; color: #721c24; }

  #dist-chart { margin-bottom: 2rem; }
</style>
</head>
<body>
<h1>Roulette Fairness &mdash; Sequential Probability Ratio Test</h1>
<div class="params" id="params"></div>
<div class="summary-bar" id="summary-bar"></div>
<div id="dist-chart"></div>
<div id="runs"></div>

<script>
const DATA = """
        + json.dumps(data)
        + """;

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

const COLOR_MAP = {
  red:   { line: "#dc3545", accept: "rgba(220,53,69,0.15)", reject: "rgba(220,53,69,0.15)" },
  black: { line: "#333",    accept: "rgba(51,51,51,0.15)",  reject: "rgba(51,51,51,0.15)" },
  green: { line: "#28a745", accept: "rgba(40,167,69,0.15)", reject: "rgba(40,167,69,0.15)" },
};

function waldPlot(divId, series, title, xMax, colorKey) {
  const upper = series.upper, lower = series.lower;
  const yVals = series.llrs;
  const yMax = Math.max(Math.max(...yVals), upper) * 1.3;
  const yMin = Math.min(Math.min(...yVals), lower) * 1.3;
  const lc = COLOR_MAP[colorKey] || COLOR_MAP.black;

  const traces = [
    { x: [-0.5, xMax + 0.5, xMax + 0.5, -0.5], y: [upper, upper, yMax, yMax],
      fill: "toself", fillcolor: "rgba(212,237,218,0.6)", line: {width: 0},
      name: "Accept H\\u2081", showlegend: true, hoverinfo: "skip" },
    { x: [-0.5, xMax + 0.5, xMax + 0.5, -0.5], y: [lower, lower, yMin, yMin],
      fill: "toself", fillcolor: "rgba(248,215,218,0.6)", line: {width: 0},
      name: "Reject H\\u2081", showlegend: true, hoverinfo: "skip" },
    { x: [-0.5, xMax + 0.5], y: [upper, upper],
      mode: "lines", line: {color: "#28a745", width: 1.5, dash: "dash"},
      showlegend: false, hoverinfo: "skip" },
    { x: [-0.5, xMax + 0.5], y: [lower, lower],
      mode: "lines", line: {color: "#dc3545", width: 1.5, dash: "dash"},
      showlegend: false, hoverinfo: "skip" },
    { x: series.indices, y: yVals,
      mode: "lines+markers", marker: {symbol: "x", size: 5, color: lc.line},
      line: {color: lc.line, width: 0.8},
      name: "Cumulative LLR", showlegend: false,
      hovertemplate: "Spin %{x}<br>LLR: %{y:.3f}<extra></extra>" },
  ];

  const layout = {
    title: {text: title, font: {size: 13}},
    xaxis: {title: "Spin number", range: [-0.5, xMax + 0.5]},
    yaxis: {title: "Cumulative LLR", range: [yMin, yMax]},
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
  `<div class="card"><div>Fair roulette</div><div class="number ${cardClass(fairOk, n)}">${fairOk}/${n}</div><div>correctly identified</div></div>` +
  `<div class="card"><div>Rigged roulette</div><div class="number ${cardClass(riggedOk, n)}">${riggedOk}/${n}</div><div>correctly identified</div></div>` +
  `<div class="card"><div>Overall</div><div class="number ${cardClass(totalOk, 2*n)}">${totalOk}/${2*n}</div><div>correct</div></div>`;

// --- Distribution chart ---
if (n > 1) {
  const fairSpins = DATA.runs.map(r => r.fair.total_spins).sort((a, b) => a - b);
  const riggedSpins = DATA.runs.map(r => r.rigged.total_spins).sort((a, b) => a - b);

  function percentile(data, p) {
    const k = (data.length - 1) * p / 100;
    const f = Math.floor(k);
    const c = Math.min(f + 1, data.length - 1);
    return data[f] + (k - f) * (data[c] - data[f]);
  }

  const traces = [
    { x: fairSpins, type: "box", name: "Fair Roulette",
      marker: {color: "#4a90d9"}, boxpoints: "all", jitter: 0.4, pointpos: 0,
      boxmean: false, hoverinfo: "x" },
    { x: riggedSpins, type: "box", name: "Rigged Roulette",
      marker: {color: "#d94a4a"}, boxpoints: "all", jitter: 0.4, pointpos: 0,
      boxmean: false, hoverinfo: "x" },
  ];

  const shapes = [];
  [{data: fairSpins, color: "#4a90d9", yi: 0}, {data: riggedSpins, color: "#d94a4a", yi: 1}].forEach(s => {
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
    title: {text: "Spin Count Distribution Across Runs", font: {size: 14}},
    xaxis: {title: "Total spins"},
    margin: {t: 40, b: 50, l: 20, r: 20},
    height: 300,
    showlegend: true,
    legend: {orientation: "h", y: -0.25, font: {size: 10}},
    shapes: shapes,
    annotations: [
      statsAnnotation("Fair", fairSpins, 0.45),
      statsAnnotation("Rigged", riggedSpins, 1.45),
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
    `<span class="badge ${fairBadge}">Fair: R=${run.fair.red.verdict} B=${run.fair.black.verdict} G=${run.fair.green.verdict}</span>` +
    `<span class="badge ${riggedBadge}">Rigged: R=${run.rigged.red.verdict} B=${run.rigged.black.verdict} G=${run.rigged.green.verdict}</span>` +
    `</span>`;
  details.appendChild(summary);

  const body = document.createElement("div");
  body.className = "run-body";

  [run.fair, run.rigged].forEach((exp, ei) => {
    const expDiv = document.createElement("div");
    expDiv.className = "experiment";

    const okClass = exp.correct ? "ok" : "wrong";
    const header = document.createElement("div");
    header.innerHTML = `<div class="ground-truth">Ground truth: ${escapeHtml(exp.ground_truth)}</div>` +
      `<div class="exp-summary">` +
      `<span>Red: <b>${exp.red.verdict}</b> (${exp.red.n_observed})</span>` +
      `<span>Black: <b>${exp.black.verdict}</b> (${exp.black.n_observed})</span>` +
      `<span>Green: <b>${exp.green.verdict}</b> (${exp.green.n_observed})</span>` +
      `<span class="verdict-tag ${okClass}">${exp.correct ? "Correct" : "Incorrect"}</span>` +
      `</div>`;
    expDiv.appendChild(header);

    const row = document.createElement("div");
    row.className = "plot-row";
    const rDiv = document.createElement("div");
    rDiv.id = `wald-${idx}-${ei}-r`;
    const bDiv = document.createElement("div");
    bDiv.id = `wald-${idx}-${ei}-b`;
    const gDiv = document.createElement("div");
    gDiv.id = `wald-${idx}-${ei}-g`;
    row.appendChild(rDiv);
    row.appendChild(bDiv);
    row.appendChild(gDiv);
    expDiv.appendChild(row);

    body.appendChild(expDiv);
  });

  details.appendChild(body);
  runsDiv.appendChild(details);

  let rendered = false;
  details.addEventListener("toggle", () => {
    if (details.open && !rendered) {
      rendered = true;
      [run.fair, run.rigged].forEach((exp, ei) => {
        const xMax = exp.total_spins - 1;
        waldPlot(`wald-${idx}-${ei}-r`, exp.red,   "Red Bias Test",   xMax, "red");
        waldPlot(`wald-${idx}-${ei}-b`, exp.black,  "Black Bias Test", xMax, "black");
        waldPlot(`wald-${idx}-${ei}-g`, exp.green,  "Green Bias Test", xMax, "green");
      });
    }
  });
});
</script>
</body>
</html>"""
    )

    with open(output, "w") as f:
        f.write(page)
    print(f"\nReport written to {output}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test a fair and a rigged roulette with triple SPRT.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Type I error rate (default: 0.05)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.10,
        help="Type II error rate (default: 0.10)",
    )
    parser.add_argument(
        "--p-green-rigged",
        type=float,
        default=0.10,
        help="P(green) for the rigged roulette (default: 0.10)",
    )
    parser.add_argument(
        "--p1-color",
        type=float,
        default=0.55,
        help="Alternative hypothesis P for red/black bias (default: 0.55)",
    )
    parser.add_argument(
        "--p1-green",
        type=float,
        default=0.08,
        help="Alternative hypothesis P for green bias (default: 0.08)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=500,
        help="Hard cap on samples per SPRT (default: 500)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="RNG seed (default: 42)"
    )
    parser.add_argument(
        "--runs",
        "-n",
        type=int,
        default=1,
        help="Number of independent runs (default: 1)",
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Disable HTML report generation"
    )
    parser.add_argument(
        "--output",
        default="result.html",
        help="Output HTML path (default: result.html)",
    )
    args = parser.parse_args()

    runs: list[RunResult] = []
    for i in range(args.runs):
        run = run_once(
            run_index=i,
            p_green_rigged=args.p_green_rigged,
            p1_color=args.p1_color,
            p1_green=args.p1_green,
            alpha=args.alpha,
            beta=args.beta,
            max_samples=args.max_samples,
            base_seed=args.seed,
        )
        runs.append(run)

    # --- Console output ---
    fair_correct = sum(1 for r in runs if r.fair.correctly_identified)
    rigged_correct = sum(1 for r in runs if r.rigged.correctly_identified)
    total = len(runs)

    print(f"\n{'=' * 60}")
    print(
        f"  Summary: {fair_correct + rigged_correct}/{2 * total} correct "
        f"(fair {fair_correct}/{total}, rigged {rigged_correct}/{total})"
    )
    print(f"{'=' * 60}")

    for run in runs:
        print(f"\n--- Run {run.run_index + 1} ---")
        print_summary(run.fair)
        print_summary(run.rigged)

    if not args.no_plot:
        generate_html(runs, args.output, sys.argv)


if __name__ == "__main__":
    main()
