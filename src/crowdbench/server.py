"""Lightweight HTTP server for the CrowdBench interactive dashboard."""

from __future__ import annotations

import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

from .generator import generate_simulation_data
from .models import SimulationConfig
from .replay import replay_events

STATIC_DIR = Path(__file__).parent / "static"


def run_simulation_payload(params: Dict[str, Any]) -> Dict[str, Any]:
    """Run a simulation from query/body parameters and return JSON-serializable dict."""
    cfg = SimulationConfig(
        seed=int(params.get("seed", 42)),
        num_pairs=int(params.get("num_pairs", 1500)),
        num_matchers=int(params.get("num_matchers", 200)),
        base_acceptance_rate=float(params.get("base_acceptance_rate", 0.20)),
        missing_feedback_rate=float(params.get("missing_feedback_rate", 0.15)),
        prior_strength=float(params.get("prior_strength", 10.0)),
    )
    _, matchers, events = generate_simulation_data(cfg)
    result = replay_events(matchers, events, cfg)

    # Group by archetype for summary comparison
    by_arch: Dict[str, List[Dict[str, Any]]] = {}
    snapshots_dicts = [asdict(s) for s in result.final_snapshots]
    for s in snapshots_dicts:
        by_arch.setdefault(s["archetype"], []).append(s)

    archetype_summary = []
    for arch, items in sorted(by_arch.items()):
        n = len(items)
        archetype_summary.append(
            {
                "archetype": arch,
                "count": n,
                "avg_resolved_votes": round(sum(x["resolved_votes"] for x in items) / n, 1),
                "avg_raw_accuracy": round(sum(x["raw_accuracy"] for x in items) / n, 4),
                "avg_balanced_unadjusted": round(
                    sum(x["balanced_accuracy_unadjusted"] for x in items) / n, 4
                ),
                "avg_balanced_accuracy": round(sum(x["balanced_accuracy"] for x in items) / n, 4),
                "avg_uncertainty": round(sum(x["uncertainty"] for x in items) / n, 4),
                "avg_value_beyond_baseline": round(
                    sum(x["value_beyond_baseline"] for x in items) / n, 4
                ),
            }
        )

    # Pick one representative trajectory per key archetype
    rep_trajectories: Dict[str, List[Dict[str, Any]]] = {}
    seen_arch = set()
    for s in result.final_snapshots:
        if s.archetype in ("always_no", "calibrated", "drifting", "lucky_new") and s.archetype not in seen_arch:
            seen_arch.add(s.archetype)
            rep_trajectories[s.archetype] = [
                asdict(pt) for pt in result.trajectories.get(s.matcher_id, [])
            ]

    return {
        "config": asdict(cfg),
        "summary": {
            "total_events_processed": result.total_events_processed,
            "duplicate_events_ignored": result.duplicate_events_ignored,
            "resolved_pairs": result.resolved_pairs,
            "unresolved_pairs": result.unresolved_pairs,
            "later_eval_baseline_brier": round(result.later_eval_baseline_brier, 4),
            "later_eval_matcher_brier": round(result.later_eval_matcher_brier, 4),
            "later_eval_lift": round(result.later_eval_lift, 4),
        },
        "archetype_summary": archetype_summary,
        "trajectories": rep_trajectories,
        "matchers": snapshots_dicts,
    }


class CrowdBenchHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))
            return

        if parsed.path == "/api/simulate":
            qs = parse_qs(parsed.query)
            params = {k: v[0] for k, v in qs.items() if v}
            payload = run_simulation_payload(params)
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output clean
        return


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = HTTPServer((host, port), CrowdBenchHandler)
    print(f"CrowdBench dashboard running at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    serve()
