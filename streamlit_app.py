"""Streamlit dashboard for CrowdBench: Testing Matcher Scores."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict

import streamlit as st

from src.crowdbench.generator import generate_simulation_data
from src.crowdbench.models import SimulationConfig
from src.crowdbench.replay import replay_events

st.set_page_config(page_title="CrowdBench — Testing Matcher Scores", layout="wide")
st.title("CrowdBench: Testing Matcher Scores")
st.caption("Chronological event replay & scoring comparison for Rivet Dating")

with st.sidebar:
    st.header("Simulation Parameters")
    seed = st.number_input("Random Seed", min_value=0, max_value=100000, value=42, step=1)
    num_pairs = st.slider("Number of Pairs", min_value=500, max_value=5000, value=1500, step=100)
    num_matchers = st.slider("Number of Matchers", min_value=50, max_value=500, value=200, step=10)
    base_acceptance_rate = st.slider(
        "Base Acceptance Rate", min_value=0.05, max_value=0.95, value=0.20, step=0.05
    )
    missing_feedback_rate = st.slider(
        "Missing Feedback Rate", min_value=0.0, max_value=0.60, value=0.15, step=0.05
    )
    prior_strength = st.slider(
        "Prior Strength (Shrinkage)", min_value=0.0, max_value=50.0, value=10.0, step=1.0
    )

cfg = SimulationConfig(
    seed=int(seed),
    num_pairs=int(num_pairs),
    num_matchers=int(num_matchers),
    base_acceptance_rate=float(base_acceptance_rate),
    missing_feedback_rate=float(missing_feedback_rate),
    prior_strength=float(prior_strength),
)

_, matchers, events = generate_simulation_data(cfg)
result = replay_events(matchers, events, cfg)
snapshots = [asdict(s) for s in result.final_snapshots]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Resolved Pairs", result.resolved_pairs)
col2.metric("Unresolved (Missing Feedback)", result.unresolved_pairs)
col3.metric("Duplicate Events Ignored", result.duplicate_events_ignored)
col4.metric("Later-Pair Prediction Lift", f"{result.later_eval_lift * 100:.1f}%")

# Archetype summary
by_arch: dict[str, list[dict]] = {}
for s in snapshots:
    by_arch.setdefault(s["archetype"], []).append(s)

arch_rows = []
for arch, items in sorted(by_arch.items()):
    n = len(items)
    arch_rows.append(
        {
            "Archetype": arch,
            "Count": n,
            "Avg Resolved Votes": round(sum(x["resolved_votes"] for x in items) / n, 1),
            "Raw Accuracy": round(sum(x["raw_accuracy"] for x in items) / n, 4),
            "Balanced Acc (Unadj)": round(
                sum(x["balanced_accuracy_unadjusted"] for x in items) / n, 4
            ),
            "Balanced Acc (Adj)": round(sum(x["balanced_accuracy"] for x in items) / n, 4),
            "Avg Uncertainty (±)": round(sum(x["uncertainty"] for x in items) / n, 4),
            "Value Beyond Baseline": round(
                sum(x["value_beyond_baseline"] for x in items) / n, 4
            ),
        }
    )

st.subheader("Scoring Method Comparison by Archetype")
st.dataframe(arch_rows, use_container_width=True)

# Score trajectories for representative matchers
st.subheader("Score Trajectories Over Time (Balanced Accuracy)")
rep_series: dict[str, list[float]] = {}
seen_arch = set()
for s in result.final_snapshots:
    if s.archetype in ("calibrated", "always_no", "drifting", "lucky_new") and s.archetype not in seen_arch:
        seen_arch.add(s.archetype)
        pts = result.trajectories.get(s.matcher_id, [])
        rep_series[s.archetype] = [pt.balanced_accuracy for pt in pts]

if rep_series:
    max_len = max(len(v) for v in rep_series.values())
    chart_data = {
        k: v + [v[-1]] * (max_len - len(v)) if v else [0.5] * max_len
        for k, v in rep_series.items()
    }
    st.line_chart(chart_data)

# Per-matcher table
st.subheader("Matcher Details")
sorted_matchers = sorted(snapshots, key=lambda x: x["resolved_votes"], reverse=True)
st.dataframe(sorted_matchers, use_container_width=True)

# Export buttons
st.subheader("Export Results")
exp_col1, exp_col2 = st.columns(2)
json_bytes = json.dumps(
    {
        "config": asdict(cfg),
        "summary": {
            "resolved_pairs": result.resolved_pairs,
            "unresolved_pairs": result.unresolved_pairs,
            "duplicate_events_ignored": result.duplicate_events_ignored,
            "later_eval_lift": result.later_eval_lift,
        },
        "archetype_summary": arch_rows,
        "matchers": snapshots,
    },
    indent=2,
).encode("utf-8")
exp_col1.download_button(
    "Download JSON", data=json_bytes, file_name="crowdbench_results.json", mime="application/json"
)

csv_buf = io.StringIO()
if snapshots:
    writer = csv.DictWriter(csv_buf, fieldnames=list(snapshots[0].keys()))
    writer.writeheader()
    writer.writerows(snapshots)
exp_col2.download_button(
    "Download CSV", data=csv_buf.getvalue().encode("utf-8"), file_name="crowdbench_matchers.csv", mime="text/csv"
)
