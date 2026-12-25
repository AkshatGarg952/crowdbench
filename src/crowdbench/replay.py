"""Chronological event replay engine with no future leakage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .models import Event, EventType, Matcher, MatcherScoreSnapshot, SimulationConfig
from .scoring import (
    compute_balanced_accuracy_unadjusted,
    compute_balanced_accuracy_with_ci,
    compute_raw_accuracy,
    compute_value_beyond_baseline,
)


@dataclass
class _MatcherState:
    matcher: Matcher
    total_votes: int = 0
    resolved_votes: int = 0
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    brier_matcher_sum: float = 0.0
    brier_baseline_sum: float = 0.0


@dataclass
class ReplayResult:
    final_snapshots: List[MatcherScoreSnapshot]
    trajectories: Dict[str, List[MatcherScoreSnapshot]]
    total_events_processed: int
    duplicate_events_ignored: int
    resolved_pairs: int
    unresolved_pairs: int
    later_eval_baseline_brier: float
    later_eval_matcher_brier: float
    later_eval_lift: float


def replay_events(
    matchers: List[Matcher],
    events: List[Event],
    cfg: SimulationConfig,
    sample_every_n_decisions: int = 50,
) -> ReplayResult:
    """Replay events in chronological order without future leakage."""
    seen_event_ids: Set[str] = set()
    duplicate_count = 0
    processed_count = 0

    states: Dict[str, _MatcherState] = {
        m.matcher_id: _MatcherState(matcher=m) for m in matchers
    }
    # pair_id -> list of (matcher_id, vote)
    pair_votes: Dict[str, List[Tuple[str, bool]]] = {}
    introduced_pairs: Set[str] = set()
    resolved_pair_outcomes: Dict[str, bool] = {}

    running_accepted = 0
    running_decisions = 0
    trajectories: Dict[str, List[MatcherScoreSnapshot]] = {
        m.matcher_id: [] for m in matchers
    }

    # For out-of-sample evaluation: learn on earlier pairs, evaluate on later pairs
    split_decision_idx = int(cfg.num_pairs * (1.0 - cfg.missing_feedback_rate) * cfg.eval_split_ratio)
    later_baseline_brier_sum = 0.0
    later_matcher_brier_sum = 0.0
    later_eval_count = 0

    def _snapshot(st: _MatcherState, ts: int) -> MatcherScoreSnapshot:
        raw = compute_raw_accuracy(st.tp, st.fp, st.tn, st.fn)
        bal_unadj = compute_balanced_accuracy_unadjusted(st.tp, st.fp, st.tn, st.fn)
        bal_adj, ci_lo, ci_hi, unc = compute_balanced_accuracy_with_ci(
            st.tp, st.fp, st.tn, st.fn, prior_strength=cfg.prior_strength
        )
        vbb = compute_value_beyond_baseline(
            st.brier_matcher_sum, st.brier_baseline_sum, st.resolved_votes
        )
        return MatcherScoreSnapshot(
            matcher_id=st.matcher.matcher_id,
            archetype=st.matcher.archetype.value,
            timestamp=ts,
            total_votes=st.total_votes,
            resolved_votes=st.resolved_votes,
            tp=st.tp,
            fp=st.fp,
            tn=st.tn,
            fn=st.fn,
            raw_accuracy=raw,
            balanced_accuracy_unadjusted=bal_unadj,
            balanced_accuracy=bal_adj,
            balanced_accuracy_ci_low=ci_lo,
            balanced_accuracy_ci_high=ci_hi,
            value_beyond_baseline=vbb,
            uncertainty=unc,
        )

    last_ts = 0
    for ev in events:
        if ev.event_id in seen_event_ids:
            duplicate_count += 1
            continue
        seen_event_ids.add(ev.event_id)
        processed_count += 1
        last_ts = ev.timestamp

        if ev.event_type == EventType.VOTE:
            if ev.matcher_id and ev.vote is not None and ev.matcher_id in states:
                states[ev.matcher_id].total_votes += 1
                pair_votes.setdefault(ev.pair_id, []).append((ev.matcher_id, ev.vote))

        elif ev.event_type == EventType.INTRODUCTION:
            introduced_pairs.add(ev.pair_id)

        elif ev.event_type == EventType.DECISION:
            if ev.accepted is None:
                continue
            outcome = ev.accepted
            resolved_pair_outcomes[ev.pair_id] = outcome

            # Baseline prediction uses ONLY outcomes observed BEFORE this decision
            p_base = (running_accepted / running_decisions) if running_decisions > 0 else 0.5
            y = 1.0 if outcome else 0.0
            brier_base = (p_base - y) ** 2

            votes_for_pair = pair_votes.get(ev.pair_id, [])
            # Out-of-sample later evaluation: aggregate votes weighted by current balanced accuracy
            if running_decisions >= split_decision_idx and votes_for_pair:
                weighted_sum = 0.0
                weight_total = 0.0
                for mid, v in votes_for_pair:
                    st = states[mid]
                    bal_adj, _, _, _ = compute_balanced_accuracy_with_ci(
                        st.tp, st.fp, st.tn, st.fn, prior_strength=cfg.prior_strength
                    )
                    w = max(0.0, bal_adj - 0.5)
                    weighted_sum += w * (1.0 if v else 0.0)
                    weight_total += w
                p_crowd = (weighted_sum / weight_total) if weight_total > 1e-6 else p_base
                # Blend crowd with baseline
                p_pred = 0.5 * p_base + 0.5 * p_crowd
                later_baseline_brier_sum += brier_base
                later_matcher_brier_sum += (p_pred - y) ** 2
                later_eval_count += 1

            for mid, v in votes_for_pair:
                st = states[mid]
                st.resolved_votes += 1
                if v and outcome:
                    st.tp += 1
                elif v and not outcome:
                    st.fp += 1
                elif not v and not outcome:
                    st.tn += 1
                else:
                    st.fn += 1

                p_vote = 0.5 * p_base + 0.5 * (1.0 if v else 0.0)
                st.brier_matcher_sum += (p_vote - y) ** 2
                st.brier_baseline_sum += brier_base

            running_decisions += 1
            if outcome:
                running_accepted += 1

            if running_decisions % sample_every_n_decisions == 0:
                for mid, st in states.items():
                    trajectories[mid].append(_snapshot(st, ev.timestamp))

    final_snapshots = [_snapshot(st, last_ts) for st in states.values()]
    unresolved_pairs = len(pair_votes.keys() - resolved_pair_outcomes.keys())

    later_base_brier = (
        later_baseline_brier_sum / later_eval_count if later_eval_count > 0 else 0.0
    )
    later_match_brier = (
        later_matcher_brier_sum / later_eval_count if later_eval_count > 0 else 0.0
    )
    later_lift = (
        1.0 - (later_match_brier / later_base_brier)
        if later_base_brier > 1e-9
        else 0.0
    )

    return ReplayResult(
        final_snapshots=final_snapshots,
        trajectories=trajectories,
        total_events_processed=processed_count,
        duplicate_events_ignored=duplicate_count,
        resolved_pairs=len(resolved_pair_outcomes),
        unresolved_pairs=unresolved_pairs,
        later_eval_baseline_brier=later_base_brier,
        later_eval_matcher_brier=later_match_brier,
        later_eval_lift=later_lift,
    )
