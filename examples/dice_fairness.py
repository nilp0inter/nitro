#!/usr/bin/env python3
"""Test a fair and a rigged pair of dice using two concurrent SPRTs with ``|``.

Each roll produces two results (yellow die, violet die). Each SPRT tests
whether P(>=4) is higher than the fair 0.5.  The ``|`` (AnyOf) operator
stops as soon as **either** die is flagged — we only need to detect that
the pair contains a loaded die, not which one.

Fair dice: P(>=4) = 3/6 = 0.5 for both.
Rigged pair: one or both dice have P(>=4) inflated (default 0.65).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass

from nitro import CompositeResult, SPRTResult, SyncSequentialIterator, Verdict, sprt

# ---------------------------------------------------------------------------
# Dice model
# ---------------------------------------------------------------------------

P_HIGH_FAIR = 0.5  # P(>=4) for a fair die


def roll_die(rng: random.Random, p_high: float) -> int:
    """Roll a single die. With probability *p_high* the result is 4/5/6."""
    if rng.random() < p_high:
        return rng.choice([4, 5, 6])
    return rng.choice([1, 2, 3])


@dataclass(frozen=True, slots=True)
class Roll:
    yellow: int
    violet: int


def high_bias_llr(
    extract: str, p0: float, p1: float
) -> callable:
    """Bernoulli LLR: does the extracted die roll >=4 more often than *p0*?"""
    log_hit = math.log(p1 / p0)
    log_miss = math.log((1.0 - p1) / (1.0 - p0))

    def _llr(roll: Roll) -> float:
        value = getattr(roll, extract)
        return log_hit if value >= 4 else log_miss

    return _llr


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

RIGGING_MODES = ("yellow", "violet", "both")


@dataclass
class ExperimentResult:
    label: str
    p_high_yellow: float
    p_high_violet: float
    rigging: str | None  # None for fair, "yellow"/"violet"/"both" for rigged
    total_rolls: int
    yellow_results: list[SPRTResult[Roll]]
    violet_results: list[SPRTResult[Roll]]
    final_verdict: Verdict

    @property
    def ground_truth(self) -> str:
        if self.rigging is None:
            return "Fair pair (both dice fair)"
        if self.rigging == "both":
            return (
                f"Rigged pair (both loaded, "
                f"Y={self.p_high_yellow:.0%}, V={self.p_high_violet:.0%})"
            )
        loaded = "yellow" if self.rigging == "yellow" else "violet"
        p = self.p_high_yellow if self.rigging == "yellow" else self.p_high_violet
        return f"Rigged pair ({loaded} loaded, P(>=4)={p:.0%})"

    @property
    def correctly_identified(self) -> bool:
        if self.rigging is None:
            return self.final_verdict is Verdict.REJECT
        y = self.yellow_results[-1].verdict
        v = self.violet_results[-1].verdict
        if self.rigging == "yellow":
            return y is Verdict.ACCEPT
        if self.rigging == "violet":
            return v is Verdict.ACCEPT
        # both loaded — either accepting is correct
        return y is Verdict.ACCEPT or v is Verdict.ACCEPT

    def _series(self, results: list[SPRTResult[Roll]]) -> dict:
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
            "p_high_yellow": self.p_high_yellow,
            "p_high_violet": self.p_high_violet,
            "rigging": self.rigging,
            "total_rolls": self.total_rolls,
            "ground_truth": self.ground_truth,
            "correct": self.correctly_identified,
            "yellow": self._series(self.yellow_results),
            "violet": self._series(self.violet_results),
        }


@dataclass
class RunResult:
    run_index: int
    fair: ExperimentResult
    rigged: ExperimentResult


def run_experiment(
    *,
    p_high_yellow: float,
    p_high_violet: float,
    rigging: str | None,
    p1: float,
    alpha: float,
    beta: float,
    max_samples: int,
    seed: int,
    label: str,
) -> ExperimentResult:
    rng = random.Random(seed)

    strategy = sprt(
        key="yellow",
        llr=high_bias_llr("yellow", P_HIGH_FAIR, p1),
        alpha=alpha,
        beta=beta,
        max_samples=max_samples,
    ) | sprt(
        key="violet",
        llr=high_bias_llr("violet", P_HIGH_FAIR, p1),
        alpha=alpha,
        beta=beta,
        max_samples=max_samples,
    )

    it = SyncSequentialIterator(
        generate=lambda: Roll(
            yellow=roll_die(rng, p_high_yellow),
            violet=roll_die(rng, p_high_violet),
        ),
        criterion=strategy,
    )

    yellow_results: list[SPRTResult[Roll]] = []
    violet_results: list[SPRTResult[Roll]] = []
    final_verdict = Verdict.CONTINUE

    for result in it:
        r_yellow = result.results["yellow"]
        r_violet = result.results["violet"]
        if r_yellow is not None:
            yellow_results.append(r_yellow)  # type: ignore[arg-type]
        if r_violet is not None:
            violet_results.append(r_violet)  # type: ignore[arg-type]
        final_verdict = result.verdict

    return ExperimentResult(
        label=label,
        p_high_yellow=p_high_yellow,
        p_high_violet=p_high_violet,
        rigging=rigging,
        total_rolls=max(len(yellow_results), len(violet_results)),
        yellow_results=yellow_results,
        violet_results=violet_results,
        final_verdict=final_verdict,
    )


def run_once(
    *,
    run_index: int,
    p_high_rigged: float,
    p1: float,
    alpha: float,
    beta: float,
    max_samples: int,
    base_seed: int,
) -> RunResult:
    seed = base_seed + run_index * 1000

    fair = run_experiment(
        p_high_yellow=P_HIGH_FAIR,
        p_high_violet=P_HIGH_FAIR,
        rigging=None,
        p1=p1,
        alpha=alpha,
        beta=beta,
        max_samples=max_samples,
        seed=seed,
        label=f"Run {run_index + 1} \u2014 Fair Pair",
    )

    # Choose rigging mode randomly from seed
    rigging_rng = random.Random(seed + 999)
    mode = rigging_rng.choice(RIGGING_MODES)

    p_y = p_high_rigged if mode in ("yellow", "both") else P_HIGH_FAIR
    p_v = p_high_rigged if mode in ("violet", "both") else P_HIGH_FAIR

    rigged = run_experiment(
        p_high_yellow=p_y,
        p_high_violet=p_v,
        rigging=mode,
        p1=p1,
        alpha=alpha,
        beta=beta,
        max_samples=max_samples,
        seed=seed + 1,
        label=f"Run {run_index + 1} \u2014 Rigged Pair ({mode})",
    )
    return RunResult(run_index=run_index, fair=fair, rigged=rigged)


def print_summary(exp: ExperimentResult) -> None:
    y = exp.yellow_results[-1]
    v = exp.violet_results[-1]
    ok = "OK" if exp.correctly_identified else "WRONG"
    print(f"  [{ok:>5}] {exp.label}")
    print(
        f"         Yellow: {y.verdict.value:>8}  "
        f"({y.n_observed} samples, LLR={y.cumulative_llr:+.3f})"
    )
    print(
        f"         Violet: {v.verdict.value:>8}  "
        f"({v.n_observed} samples, LLR={v.cumulative_llr:+.3f})"
    )
    print(f"         Total rolls: {exp.total_rolls}")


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
<title>Dice Fairness SPRT Results</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #222; }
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
<h1>Dice Fairness &mdash; Sequential Probability Ratio Test</h1>
<p style="text-align:center;color:#555;">Two dice rolled together. The <code>|</code> (AnyOf) operator stops as soon as <b>either</b> die is flagged.</p>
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
  yellow: "#DAA520",
  violet: "#8B5CF6",
};

function waldPlot(divId, series, title, xMax, colorKey) {
  const upper = series.upper, lower = series.lower;
  const yVals = series.llrs;
  const yMax = Math.max(Math.max(...yVals), upper) * 1.3;
  const yMin = Math.min(Math.min(...yVals), lower) * 1.3;
  const lc = COLOR_MAP[colorKey] || "#333";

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
      mode: "lines+markers", marker: {symbol: "x", size: 5, color: lc},
      line: {color: lc, width: 0.8},
      name: "Cumulative LLR", showlegend: false,
      hovertemplate: "Roll %{x}<br>LLR: %{y:.3f}<extra></extra>" },
  ];

  const layout = {
    title: {text: title, font: {size: 13}},
    xaxis: {title: "Roll number", range: [-0.5, xMax + 0.5]},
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
  `<div class="card"><div>Fair pair</div><div class="number ${cardClass(fairOk, n)}">${fairOk}/${n}</div><div>correctly identified</div></div>` +
  `<div class="card"><div>Rigged pair</div><div class="number ${cardClass(riggedOk, n)}">${riggedOk}/${n}</div><div>correctly identified</div></div>` +
  `<div class="card"><div>Overall</div><div class="number ${cardClass(totalOk, 2*n)}">${totalOk}/${2*n}</div><div>correct</div></div>`;

// --- Distribution chart ---
if (n > 1) {
  const fairRolls = DATA.runs.map(r => r.fair.total_rolls).sort((a, b) => a - b);
  const riggedRolls = DATA.runs.map(r => r.rigged.total_rolls).sort((a, b) => a - b);

  function percentile(data, p) {
    const k = (data.length - 1) * p / 100;
    const f = Math.floor(k);
    const c = Math.min(f + 1, data.length - 1);
    return data[f] + (k - f) * (data[c] - data[f]);
  }

  const traces = [
    { x: fairRolls, type: "box", name: "Fair Pair",
      marker: {color: "#4a90d9"}, boxpoints: "all", jitter: 0.4, pointpos: 0,
      boxmean: false, hoverinfo: "x" },
    { x: riggedRolls, type: "box", name: "Rigged Pair",
      marker: {color: "#d94a4a"}, boxpoints: "all", jitter: 0.4, pointpos: 0,
      boxmean: false, hoverinfo: "x" },
  ];

  const shapes = [];
  [{data: fairRolls, color: "#4a90d9", yi: 0}, {data: riggedRolls, color: "#d94a4a", yi: 1}].forEach(s => {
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
    title: {text: "Roll Count Distribution Across Runs", font: {size: 14}},
    xaxis: {title: "Total rolls"},
    margin: {t: 40, b: 50, l: 20, r: 20},
    height: 300,
    showlegend: true,
    legend: {orientation: "h", y: -0.25, font: {size: 10}},
    shapes: shapes,
    annotations: [
      statsAnnotation("Fair", fairRolls, 0.45),
      statsAnnotation("Rigged", riggedRolls, 1.45),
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
  const riggedMode = run.rigged.rigging;
  summary.innerHTML =
    `<span class="run-title">Run ${idx + 1}</span>` +
    `<span style="color:#888;font-size:0.85rem;">(rigged: ${riggedMode})</span>` +
    `<span class="run-badges">` +
    `<span class="badge ${fairBadge}">Fair: Y=${run.fair.yellow.verdict} V=${run.fair.violet.verdict}</span>` +
    `<span class="badge ${riggedBadge}">Rigged: Y=${run.rigged.yellow.verdict} V=${run.rigged.violet.verdict}</span>` +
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
      `<span>Yellow: <b>${exp.yellow.verdict}</b> (${exp.yellow.n_observed})</span>` +
      `<span>Violet: <b>${exp.violet.verdict}</b> (${exp.violet.n_observed})</span>` +
      `<span class="verdict-tag ${okClass}">${exp.correct ? "Correct" : "Incorrect"}</span>` +
      `</div>`;
    expDiv.appendChild(header);

    const row = document.createElement("div");
    row.className = "plot-row";
    const yDiv = document.createElement("div");
    yDiv.id = `wald-${idx}-${ei}-y`;
    const vDiv = document.createElement("div");
    vDiv.id = `wald-${idx}-${ei}-v`;
    row.appendChild(yDiv);
    row.appendChild(vDiv);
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
        const xMax = exp.total_rolls - 1;
        waldPlot(`wald-${idx}-${ei}-y`, exp.yellow, "Yellow Die \u2014 High Bias Test", xMax, "yellow");
        waldPlot(`wald-${idx}-${ei}-v`, exp.violet, "Violet Die \u2014 High Bias Test", xMax, "violet");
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
        description="Test a fair and a rigged pair of dice with dual SPRT (AnyOf).",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="Type I error rate (default: 0.05)"
    )
    parser.add_argument(
        "--beta", type=float, default=0.10, help="Type II error rate (default: 0.10)"
    )
    parser.add_argument(
        "--p-high-rigged",
        type=float,
        default=0.65,
        help="P(>=4) for rigged dice (default: 0.65)",
    )
    parser.add_argument(
        "--p1",
        type=float,
        default=0.58,
        help="Alternative hypothesis P(>=4) for the SPRT (default: 0.58)",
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
        "--runs", "-n", type=int, default=1, help="Number of independent runs (default: 1)"
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Disable HTML report generation"
    )
    parser.add_argument(
        "--output", default="result.html", help="Output HTML path (default: result.html)"
    )
    args = parser.parse_args()

    runs: list[RunResult] = []
    for i in range(args.runs):
        run = run_once(
            run_index=i,
            p_high_rigged=args.p_high_rigged,
            p1=args.p1,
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
