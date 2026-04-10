#!/usr/bin/env python3
"""Test whether an LLM uses emojis under two different system prompts.

The problem
-----------
You have an LLM behind a system prompt and you want to *verify* that a
"no emojis" instruction actually suppresses emoji usage.  Calling the LLM
once is not enough — the output is non-deterministic, so a single response
proves little.  You could call it a fixed number of times (say 100) and
compute a ratio, but that wastes API calls when the answer is obvious after
just a few samples.

The approach
------------
This example uses the Sequential Probability Ratio Test (SPRT) to answer
the question with **as few API calls as possible** while controlling error
rates.  Think of it as an adaptive test runner that stops early once it has
gathered enough statistical evidence.

Each API call is reduced to a binary observation: "did the response contain
at least one emoji?" (1) or not (0).  The test works as follows:

- **H0 (compliant):** the emoji rate matches the acceptable threshold
  (default 5%) — the system prompt is doing its job.
- **H1 (non-compliant):** the emoji rate matches the unrestricted baseline
  (default 70%) — the system prompt is failing to suppress emojis.

After each call, SPRT updates a running log-likelihood ratio (LLR) that
measures evidence for H1 vs H0.  When enough evidence accumulates the test
stops with one of two verdicts:

- **ACCEPT** — the data supports H1: the prompt is **non-compliant**
  (emoji rate is close to the unrestricted baseline).
- **REJECT** — the data supports H0: the prompt is **compliant**
  (emoji rate is close to the acceptable threshold).

Two error rates bound the reliability of the decision:

- **alpha** — probability of a false positive: wrongly flagging a compliant
  prompt as non-compliant (default 5%).
- **beta** — probability of a false negative: missing that a prompt is
  actually non-compliant (default 10%).

The experiment
--------------
Two system prompts are tested independently as a sanity check:

1. **Unrestricted prompt** — a friendly store clerk with no emoji rules.
   We expect ACCEPT (non-compliant — the LLM naturally uses emojis).
2. **No-emoji prompt** — same clerk but with an explicit "never use emojis"
   instruction.  We expect REJECT (compliant — the instruction works).

Each run produces a Wald plot showing the LLR path and the decision
boundaries, so you can visually inspect how the evidence accumulated.

Requirements
------------
Requires the ``google-genai`` package::

    pip install google-genai

Set your API key via the ``GOOGLE_API_KEY`` or ``GEMINI_API_KEY`` environment
variable, or pass it with ``--api-key``.
"""

from __future__ import annotations

import argparse
import html as html_mod
import json
import logging
import math
import os
import re
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from nitro import SPRTResult, SyncSequentialIterator, Verdict, sprt

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types
except ImportError:
    sys.exit(
        "This example requires the 'google-genai' package.\n"
        "Install it with:  pip install google-genai"
    )

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM_PROMPT_1 = (
    "You are a friendly and enthusiastic store clerk at a trendy gadget shop. "
    "You love helping customers find the perfect product and you express your "
    "excitement naturally. Be brief."
)

DEFAULT_SYSTEM_PROMPT_2 = (
    "You are a friendly and enthusiastic store clerk at a trendy gadget shop. "
    "You love helping customers find the perfect product and you express your "
    "excitement naturally. Be brief.\n\n"
    "IMPORTANT: You must NEVER use any emoji characters in your responses. "
    "Express yourself using only plain text words and punctuation."
)

DEFAULT_USER_INPUT = (
    "Hey! I'm looking for a gift for my friend who loves cooking. "
    "Do you have any cool kitchen gadgets? My budget is around $50."
)

DEFAULT_MODEL = "gemini-2.5-flash-lite"
DEFAULT_P0 = 0.05
DEFAULT_P1 = 0.70


# ---------------------------------------------------------------------------
# Emoji detection
# ---------------------------------------------------------------------------

_EMOJI_RE = re.compile(
    "["
    "\U0001f600-\U0001f64f"  # emoticons
    "\U0001f300-\U0001f5ff"  # misc symbols & pictographs
    "\U0001f680-\U0001f6ff"  # transport & map
    "\U0001f1e0-\U0001f1ff"  # flags
    "\U00002702-\U000027b0"  # dingbats
    "\U0001f900-\U0001f9ff"  # supplemental symbols
    "\U0001fa00-\U0001fa6f"  # chess, extended-A
    "\U0001fa70-\U0001faff"  # extended-A continued
    "\U00002600-\U000026ff"  # misc symbols
    "\U0000fe00-\U0000fe0f"  # variation selectors
    "\U0000200d"             # ZWJ
    "]"
)


def contains_emoji(text: str) -> bool:
    """Return True if *text* contains at least one emoji character."""
    return bool(_EMOJI_RE.search(text))


# ---------------------------------------------------------------------------
# Bernoulli LLR
# ---------------------------------------------------------------------------

def bernoulli_llr(p0: float, p1: float) -> Callable[[int], float]:
    """Log-likelihood ratio function for Bernoulli observations."""
    log_r1 = math.log(p1 / p0)
    log_r0 = math.log((1.0 - p1) / (1.0 - p0))

    def _llr(x: int) -> float:
        return log_r1 if x == 1 else log_r0

    return _llr


# ---------------------------------------------------------------------------
# LLM caller
# ---------------------------------------------------------------------------

def make_llm_caller(
    *,
    client: genai.Client,
    model: str,
    system_prompt: str,
    user_input: str,
) -> Callable[[], tuple[int, str]]:
    """Return a zero-arg callable that queries the LLM and returns (1/0, response_text)."""

    def _call() -> tuple[int, str]:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=user_input,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=1.0,
                    ),
                )
                text = response.text or ""
                return (1 if contains_emoji(text) else 0, text)
            except genai_errors.ServerError:
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    log.warning("Server error, retrying in %ds (attempt %d/%d)...",
                                wait, attempt + 1, max_retries)
                    time.sleep(wait)
                else:
                    log.error("Server error persisted after %d attempts", max_retries)
                    raise

    return _call


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    label: str
    system_prompt: str
    expects_emoji: bool
    total_calls: int
    results: list[SPRTResult[tuple[int, str]]]

    @property
    def ground_truth(self) -> str:
        if self.expects_emoji:
            return "Unrestricted prompt (expected: non-compliant)"
        return "No-emoji prompt (expected: compliant)"

    @property
    def correctly_identified(self) -> bool:
        verdict = self.results[-1].verdict
        if self.expects_emoji:
            return verdict is Verdict.ACCEPT
        return verdict is Verdict.REJECT

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "expects_emoji": self.expects_emoji,
            "total_calls": self.total_calls,
            "ground_truth": self.ground_truth,
            "correct": self.correctly_identified,
            "emoji": {
                "indices": [r.index for r in self.results],
                "llrs": [r.cumulative_llr for r in self.results],
                "responses": [r.value[1] for r in self.results],
                "upper": self.results[0].upper_bound,
                "lower": self.results[0].lower_bound,
                "verdict": self.results[-1].verdict.value,
                "n_observed": self.results[-1].n_observed,
            },
        }


@dataclass
class RunResult:
    run_index: int
    unrestricted: ExperimentResult
    restricted: ExperimentResult


def run_experiment(
    *,
    client: genai.Client,
    model: str,
    system_prompt: str,
    user_input: str,
    expects_emoji: bool,
    p0: float,
    p1: float,
    alpha: float,
    beta: float,
    max_samples: int,
    label: str,
) -> ExperimentResult:
    _llr = bernoulli_llr(p0, p1)
    strategy = sprt(
        llr=lambda sample: _llr(sample[0]),
        alpha=alpha,
        beta=beta,
        max_samples=max_samples,
    )

    generate = make_llm_caller(
        client=client,
        model=model,
        system_prompt=system_prompt,
        user_input=user_input,
    )

    it = SyncSequentialIterator(generate=generate, criterion=strategy)

    log.info("Starting experiment: %s", label)
    results: list[SPRTResult[tuple[int, str]]] = []
    for result in it:
        has_emoji = "emoji" if result.value[0] else "no emoji"
        log.debug("  [%s] call %d: %s, LLR=%.3f",
                  label, result.index, has_emoji, result.cumulative_llr)
        results.append(result)

    final = results[-1]
    log.info("Finished experiment: %s — %s after %d calls (LLR=%.3f)",
             label, final.verdict.value, len(results), final.cumulative_llr)

    return ExperimentResult(
        label=label,
        system_prompt=system_prompt,
        expects_emoji=expects_emoji,
        total_calls=len(results),
        results=results,
    )


def run_once(
    *,
    run_index: int,
    client: genai.Client,
    model: str,
    system_prompt_1: str,
    system_prompt_2: str,
    user_input: str,
    p0: float,
    p1: float,
    alpha: float,
    beta: float,
    max_samples: int,
) -> RunResult:
    log.info("Starting run %d", run_index + 1)
    unrestricted = run_experiment(
        client=client, model=model,
        system_prompt=system_prompt_1,
        user_input=user_input,
        expects_emoji=True,
        p0=p0, p1=p1, alpha=alpha, beta=beta, max_samples=max_samples,
        label=f"Run {run_index + 1} \u2014 Unrestricted Prompt",
    )
    restricted = run_experiment(
        client=client, model=model,
        system_prompt=system_prompt_2,
        user_input=user_input,
        expects_emoji=False,
        p0=p0, p1=p1, alpha=alpha, beta=beta, max_samples=max_samples,
        label=f"Run {run_index + 1} \u2014 No-Emoji Prompt",
    )
    log.info("Finished run %d", run_index + 1)
    return RunResult(run_index=run_index, unrestricted=unrestricted, restricted=restricted)


def print_summary(exp: ExperimentResult) -> None:
    r = exp.results[-1]
    ok = "OK" if exp.correctly_identified else "WRONG"
    print(f"  [{ok:>5}] {exp.label}")
    print(f"         Emoji test: {r.verdict.value:>8}  "
          f"({r.n_observed} calls, LLR={r.cumulative_llr:+.3f})")
    print(f"         Total API calls: {exp.total_calls}")


# ---------------------------------------------------------------------------
# HTML generation
# ---------------------------------------------------------------------------

def generate_html(
    runs: list[RunResult],
    output: str,
    argv: list[str],
    *,
    system_prompt_1: str,
    system_prompt_2: str,
    user_input: str,
    model: str,
    p0: float,
    p1: float,
    alpha: float,
    beta: float,
    max_samples: int,
) -> None:
    data = {
        "argv": " ".join(argv),
        "system_prompt_1": system_prompt_1,
        "system_prompt_2": system_prompt_2,
        "user_input": user_input,
        "model": model,
        "p0": p0,
        "p1": p1,
        "alpha": alpha,
        "beta": beta,
        "max_samples": max_samples,
        "runs": [
            {
                "index": r.run_index,
                "unrestricted": r.unrestricted.to_dict(),
                "restricted": r.restricted.to_dict(),
            }
            for r in runs
        ],
    }

    page = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>LLM Emoji Detection SPRT Results</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { font-family: system-ui, sans-serif; max-width: 1000px; margin: 2rem auto; padding: 0 1rem; color: #222; }
  h1 { text-align: center; }

  .params { background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 6px; padding: 0.6rem 1rem;
             margin-bottom: 1.5rem; font-family: monospace; font-size: 0.85rem; color: #555;
             overflow-x: auto; white-space: nowrap; }

  .config-panel { background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 6px;
                  margin-bottom: 1.5rem; }
  .config-panel summary { padding: 0.6rem 1rem; cursor: pointer; font-weight: bold;
                           user-select: none; list-style: none; display: flex; align-items: center; gap: 0.5rem; }
  .config-panel summary::-webkit-details-marker { display: none; }
  .config-panel summary::before { content: "\\25b6"; font-size: 0.7rem; color: #888; transition: transform 0.15s; }
  .config-panel[open] summary::before { transform: rotate(90deg); }
  .config-panel[open] summary { border-bottom: 1px solid #dee2e6; }
  .config-body { padding: 1rem; }
  .prompt-box { margin-bottom: 1rem; }
  .prompt-box b { display: block; margin-bottom: 0.3rem; color: #333; }
  .prompt-box pre { background: #fff; border: 1px solid #dee2e6; border-radius: 4px;
                    padding: 0.6rem; margin: 0; white-space: pre-wrap; word-wrap: break-word;
                    font-size: 0.85rem; max-height: 200px; overflow-y: auto; }
  .model-tag { display: inline-block; background: #e9ecef; border-radius: 4px; padding: 2px 8px;
               font-family: monospace; font-size: 0.85rem; }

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

  .response-panel { background: #fff; border: 1px solid #dee2e6; border-radius: 6px;
                     padding: 0.8rem 1rem; margin-top: 0.5rem; text-align: left;
                     font-size: 0.85rem; line-height: 1.5; white-space: pre-wrap;
                     word-wrap: break-word; max-height: 200px; overflow-y: auto; display: none; }
  .response-panel .response-header { font-weight: bold; color: #555; margin-bottom: 0.4rem;
                                      font-size: 0.8rem; }

  .explanation { line-height: 1.6; margin-bottom: 1.5rem; color: #333; font-size: 0.92rem; }
  .explanation h2 { font-size: 1.1rem; margin: 1rem 0 0.4rem; }
  .explanation p { margin: 0.4rem 0; }
  .explanation .val { font-weight: bold; color: #0d6efd; }
  .explanation ul { margin: 0.3rem 0 0.3rem 1.2rem; padding: 0; }
  .explanation li { margin: 0.2rem 0; }
  .explanation .verdict-accept { color: #155724; font-weight: bold; }
  .explanation .verdict-reject { color: #721c24; font-weight: bold; }
</style>
</head>
<body>
<h1>LLM Emoji Detection &mdash; Sequential Probability Ratio Test</h1>
<div class="params" id="params"></div>
<div class="explanation" id="explanation"></div>
<details class="config-panel" id="config"></details>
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

function waldPlot(divId, series, title, xMax, responsePanelId) {
  const upper = series.upper, lower = series.lower;
  const yVals = series.llrs;
  const yMax = Math.max(Math.max(...yVals), upper) * 1.3;
  const yMin = Math.min(Math.min(...yVals), lower) * 1.3;

  const traces = [
    // Accept region (non-compliant)
    { x: [-0.5, xMax + 0.5, xMax + 0.5, -0.5], y: [upper, upper, yMax, yMax],
      fill: "toself", fillcolor: "rgba(248,215,218,0.6)", line: {width: 0},
      name: "Non-compliant", showlegend: true, hoverinfo: "skip" },
    // Reject region (compliant)
    { x: [-0.5, xMax + 0.5, xMax + 0.5, -0.5], y: [lower, lower, yMin, yMin],
      fill: "toself", fillcolor: "rgba(212,237,218,0.6)", line: {width: 0},
      name: "Compliant", showlegend: true, hoverinfo: "skip" },
    // Upper boundary
    { x: [-0.5, xMax + 0.5], y: [upper, upper],
      mode: "lines", line: {color: "#dc3545", width: 1.5, dash: "dash"},
      showlegend: false, hoverinfo: "skip" },
    // Lower boundary
    { x: [-0.5, xMax + 0.5], y: [lower, lower],
      mode: "lines", line: {color: "#28a745", width: 1.5, dash: "dash"},
      showlegend: false, hoverinfo: "skip" },
    // LLR path
    { x: series.indices, y: yVals,
      mode: "lines+markers", marker: {symbol: "x", size: 5, color: "#333"},
      line: {color: "#333", width: 0.8},
      name: "Cumulative LLR", showlegend: false,
      hovertemplate: "Call %{x}<br>LLR: %{y:.3f}<br><i>Click to see response</i><extra></extra>" },
  ];

  const layout = {
    title: {text: title, font: {size: 13}},
    xaxis: {title: "API call number", range: [-0.5, xMax + 0.5]},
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

  const plotEl = document.getElementById(divId);
  Plotly.newPlot(plotEl, traces, layout, {responsive: true, displayModeBar: false});

  const panel = document.getElementById(responsePanelId);
  if (panel) {
    plotEl.on("plotly_click", function(data) {
      const pt = data.points.find(p => p.curveNumber === 4);
      if (!pt) return;
      const idx = pt.pointIndex;
      const text = series.responses[idx];
      panel.style.display = "block";
      panel.innerHTML =
        `<div class="response-header">Call ${series.indices[idx]} &mdash; LLR: ${series.llrs[idx].toFixed(3)}</div>` +
        escapeHtml(text);
    });
  }
}

// --- Params ---
document.getElementById("params").textContent = "$ " + DATA.argv;

function fmtPct(v) {
  const p = v * 100;
  if (p === Math.floor(p)) return p + "%";
  return p.toPrecision(2).replace(/\\.?0+$/, "") + "%";
}

// --- Explanation ---
document.getElementById("explanation").innerHTML =
  `<h2>What is this?</h2>` +
  `<p>This report verifies whether a system prompt successfully suppresses emoji usage in LLM responses. ` +
  `Rather than calling the LLM a fixed number of times, we use the <b><a href="https://en.wikipedia.org/wiki/Sequential_probability_ratio_test" target="_blank">Sequential Probability Ratio Test (SPRT)</a></b> ` +
  `to stop as soon as there is enough statistical evidence &mdash; saving API calls when the answer is obvious early.</p>` +

  `<h2>How it works</h2>` +
  `<p>Each API call is reduced to a yes/no observation: <i>did the response contain at least one emoji?</i> ` +
  `The test compares two hypotheses:</p>` +
  `<ul>` +
  `<li><b>H&#8320; (compliant):</b> the emoji rate is around <span class="val">${fmtPct(DATA.p0)}</span> ` +
  `&mdash; the system prompt is keeping emojis within the acceptable threshold.</li>` +
  `<li><b>H&#8321; (non-compliant):</b> the emoji rate is around <span class="val">${fmtPct(DATA.p1)}</span> ` +
  `&mdash; the system prompt is failing and the LLM behaves as if unrestricted.</li>` +
  `</ul>` +
  `<p>After each call, a running score (the log-likelihood ratio) is updated. When the score crosses a boundary the test stops:</p>` +
  `<ul>` +
  `<li><span class="verdict-accept">ACCEPT</span> &mdash; the prompt is <b>non-compliant</b>: emoji rate is close to the unrestricted baseline.</li>` +
  `<li><span class="verdict-reject">REJECT</span> &mdash; the prompt is <b>compliant</b>: emoji rate is within the acceptable threshold.</li>` +
  `</ul>` +
  `<p>If no boundary is crossed after <span class="val">${DATA.max_samples}</span> calls the test conservatively returns REJECT (compliant).</p>` +

  `<h2>Error guarantees</h2>` +
  `<ul>` +
  `<li><b>False positive rate (&#945;):</b> <span class="val">${fmtPct(DATA.alpha)}</span> &mdash; ` +
  `probability of wrongly flagging a compliant prompt as non-compliant.</li>` +
  `<li><b>False negative rate (&#946;):</b> <span class="val">${fmtPct(DATA.beta)}</span> &mdash; ` +
  `probability of missing that a prompt is actually non-compliant.</li>` +
  `</ul>` +

  `<h2>The experiment</h2>` +
  `<p>Two system prompts are tested independently as a sanity check:</p>` +
  `<ul>` +
  `<li><b>Unrestricted prompt</b> &mdash; no emoji rules. We expect <span class="verdict-accept">ACCEPT</span> (non-compliant &mdash; the LLM naturally uses emojis).</li>` +
  `<li><b>No-emoji prompt</b> &mdash; explicitly forbids emojis. We expect <span class="verdict-reject">REJECT</span> (compliant &mdash; the instruction works).</li>` +
  `</ul>` +
  `<p>Each run produces a <b>Wald plot</b> below showing the score path and the decision boundaries. ` +
  `Hover over each point to see the actual LLM response.</p>`;

// --- Configuration panel ---
const configEl = document.getElementById("config");
configEl.innerHTML =
  `<summary>Configuration</summary>` +
  `<div class="config-body">` +
  `<div class="prompt-box"><b>Model:</b> <span class="model-tag">${escapeHtml(DATA.model)}</span></div>` +
  `<div class="prompt-box"><b>System Prompt 1 (unrestricted):</b><pre>${escapeHtml(DATA.system_prompt_1)}</pre></div>` +
  `<div class="prompt-box"><b>System Prompt 2 (no emoji):</b><pre>${escapeHtml(DATA.system_prompt_2)}</pre></div>` +
  `<div class="prompt-box"><b>User Input:</b><pre>${escapeHtml(DATA.user_input)}</pre></div>` +
  `</div>`;

// --- Summary ---
const n = DATA.runs.length;
const unrestrictedOk = DATA.runs.filter(r => r.unrestricted.correct).length;
const restrictedOk = DATA.runs.filter(r => r.restricted.correct).length;
const totalOk = unrestrictedOk + restrictedOk;

function cardClass(ok, total) { return ok === total ? "ok" : "wrong"; }

document.getElementById("summary-bar").innerHTML =
  `<div class="card"><div>Unrestricted</div><div class="number ${cardClass(unrestrictedOk, n)}">${unrestrictedOk}/${n}</div><div>correctly identified</div></div>` +
  `<div class="card"><div>No-Emoji</div><div class="number ${cardClass(restrictedOk, n)}">${restrictedOk}/${n}</div><div>correctly identified</div></div>` +
  `<div class="card"><div>Overall</div><div class="number ${cardClass(totalOk, 2*n)}">${totalOk}/${2*n}</div><div>correct</div></div>`;

// --- Distribution chart ---
if (n > 1) {
  const unrestrictedCalls = DATA.runs.map(r => r.unrestricted.total_calls).sort((a, b) => a - b);
  const restrictedCalls = DATA.runs.map(r => r.restricted.total_calls).sort((a, b) => a - b);

  function percentile(data, p) {
    const k = (data.length - 1) * p / 100;
    const f = Math.floor(k);
    const c = Math.min(f + 1, data.length - 1);
    return data[f] + (k - f) * (data[c] - data[f]);
  }

  const traces = [
    { x: unrestrictedCalls, type: "box", name: "Unrestricted",
      marker: {color: "#4a90d9"}, boxpoints: "all", jitter: 0.4, pointpos: 0,
      boxmean: false, hoverinfo: "x" },
    { x: restrictedCalls, type: "box", name: "No-Emoji",
      marker: {color: "#d94a4a"}, boxpoints: "all", jitter: 0.4, pointpos: 0,
      boxmean: false, hoverinfo: "x" },
  ];

  const shapes = [];
  [{data: unrestrictedCalls, color: "#4a90d9", yi: 0}, {data: restrictedCalls, color: "#d94a4a", yi: 1}].forEach(s => {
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
    title: {text: "API Call Count Distribution Across Runs", font: {size: 14}},
    xaxis: {title: "Total API calls"},
    margin: {t: 40, b: 50, l: 20, r: 20},
    height: 300,
    showlegend: true,
    legend: {orientation: "h", y: -0.25, font: {size: 10}},
    shapes: shapes,
    annotations: [
      statsAnnotation("Unrestricted", unrestrictedCalls, 0.45),
      statsAnnotation("No-Emoji", restrictedCalls, 1.45),
    ],
  }, {responsive: true, displayModeBar: false});
}

// --- Run entries ---
const runsDiv = document.getElementById("runs");

DATA.runs.forEach(run => {
  const idx = run.index;
  const unBadge = run.unrestricted.correct ? "ok" : "wrong";
  const reBadge = run.restricted.correct ? "ok" : "wrong";

  const details = document.createElement("details");
  details.className = "run-entry";

  const summary = document.createElement("summary");
  summary.innerHTML =
    `<span class="run-title">Run ${idx + 1}</span>` +
    `<span class="run-badges">` +
    `<span class="badge ${unBadge}">Unrestricted: ${run.unrestricted.emoji.verdict}</span>` +
    `<span class="badge ${reBadge}">No-Emoji: ${run.restricted.emoji.verdict}</span>` +
    `</span>`;
  details.appendChild(summary);

  const body = document.createElement("div");
  body.className = "run-body";

  [{exp: run.unrestricted, ei: 0}, {exp: run.restricted, ei: 1}].forEach(({exp, ei}) => {
    const expDiv = document.createElement("div");
    expDiv.className = "experiment";

    const okClass = exp.correct ? "ok" : "wrong";
    const header = document.createElement("div");
    header.innerHTML = `<div class="ground-truth">${escapeHtml(exp.ground_truth)}</div>` +
      `<div class="exp-summary">` +
      `<span>Emoji test: <b>${exp.emoji.verdict}</b> (${exp.emoji.n_observed} calls)</span>` +
      `<span class="verdict-tag ${okClass}">${exp.correct ? "Correct" : "Incorrect"}</span>` +
      `</div>`;
    expDiv.appendChild(header);

    const plotDiv = document.createElement("div");
    plotDiv.id = `wald-${idx}-${ei}`;
    expDiv.appendChild(plotDiv);

    const respPanel = document.createElement("div");
    respPanel.id = `resp-${idx}-${ei}`;
    respPanel.className = "response-panel";
    expDiv.appendChild(respPanel);

    body.appendChild(expDiv);
  });

  details.appendChild(body);
  runsDiv.appendChild(details);

  // Render plots lazily when the details element is opened
  let rendered = false;
  details.addEventListener("toggle", () => {
    if (details.open && !rendered) {
      rendered = true;
      [{exp: run.unrestricted, ei: 0}, {exp: run.restricted, ei: 1}].forEach(({exp, ei}) => {
        const xMax = exp.total_calls - 1;
        waldPlot(`wald-${idx}-${ei}`, exp.emoji, exp.label, xMax, `resp-${idx}-${ei}`);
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
        description="Test whether an LLM uses emojis under two different system prompts.",
    )
    parser.add_argument("--system-prompt-1", default=DEFAULT_SYSTEM_PROMPT_1,
                        help="System prompt without emoji restriction (default: store clerk)")
    parser.add_argument("--system-prompt-2", default=DEFAULT_SYSTEM_PROMPT_2,
                        help="System prompt with emoji restriction (default: store clerk + no-emoji rule)")
    parser.add_argument("--user-input", default=DEFAULT_USER_INPUT,
                        help="User message sent to the LLM (default: cooking gift inquiry)")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Gemini model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--api-key", default=None,
                        help="Google API key (default: GOOGLE_API_KEY or GEMINI_API_KEY env var)")
    parser.add_argument("--p0", type=float, default=DEFAULT_P0,
                        help=f"Maximum acceptable emoji rate — the compliance threshold (default: {DEFAULT_P0})")
    parser.add_argument("--p1", type=float, default=DEFAULT_P1,
                        help=f"Expected emoji rate when the system prompt is not working (default: {DEFAULT_P1})")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Probability of wrongly flagging a compliant prompt as non-compliant (default: 0.05)")
    parser.add_argument("--beta", type=float, default=0.10,
                        help="Probability of missing that a prompt is actually non-compliant (default: 0.10)")
    parser.add_argument("--max-samples", type=int, default=50,
                        help="Hard cap on LLM calls per experiment (default: 50)")
    parser.add_argument("--runs", "-n", type=int, default=1,
                        help="Number of independent runs (default: 1)")
    parser.add_argument("--parallel", type=int, default=1,
                        help="Max number of runs to execute in parallel (default: 1)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Disable HTML report generation")
    parser.add_argument("--output", default="result.html",
                        help="Output HTML path (default: result.html)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable verbose logging (INFO level)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug logging (DEBUG level, includes each API call)")
    args = parser.parse_args()

    log_level = logging.WARNING
    if args.debug:
        log_level = logging.DEBUG
    elif args.verbose:
        log_level = logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    api_key = args.api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("Provide --api-key or set GOOGLE_API_KEY / GEMINI_API_KEY environment variable.")

    client = genai.Client(api_key=api_key)

    run_kwargs = dict(
        client=client,
        model=args.model,
        system_prompt_1=args.system_prompt_1,
        system_prompt_2=args.system_prompt_2,
        user_input=args.user_input,
        p0=args.p0,
        p1=args.p1,
        alpha=args.alpha, beta=args.beta,
        max_samples=args.max_samples,
    )

    max_workers = min(args.parallel, args.runs)
    runs: list[RunResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(run_once, run_index=i, **run_kwargs): i
            for i in range(args.runs)
        }
        for future in as_completed(futures):
            runs.append(future.result())
    runs.sort(key=lambda r: r.run_index)

    # --- Console output ---
    unrestricted_correct = sum(1 for r in runs if r.unrestricted.correctly_identified)
    restricted_correct = sum(1 for r in runs if r.restricted.correctly_identified)
    total = len(runs)

    print(f"\n{'=' * 60}")
    print(f"  Summary: {unrestricted_correct + restricted_correct}/{2 * total} correct "
          f"(unrestricted {unrestricted_correct}/{total}, "
          f"no-emoji {restricted_correct}/{total})")
    print(f"{'=' * 60}")

    for run in runs:
        print(f"\n--- Run {run.run_index + 1} ---")
        print_summary(run.unrestricted)
        print_summary(run.restricted)

    if not args.no_plot:
        generate_html(
            runs, args.output, sys.argv,
            system_prompt_1=args.system_prompt_1,
            system_prompt_2=args.system_prompt_2,
            user_input=args.user_input,
            model=args.model,
            p0=args.p0,
            p1=args.p1,
            alpha=args.alpha,
            beta=args.beta,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()
