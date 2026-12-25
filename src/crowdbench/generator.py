"""Synthetic data generator for CrowdBench."""

from __future__ import annotations

import random
from typing import List, Tuple

from .models import Event, EventType, Matcher, MatcherArchetype, Pair, SimulationConfig


def _build_matchers(cfg: SimulationConfig, rng: random.Random) -> List[Matcher]:
    """Create matchers spanning all test archetypes."""
    specs: List[Tuple[MatcherArchetype, int]] = [
        (MatcherArchetype.ALWAYS_NO, cfg.always_no_count),
        (MatcherArchetype.ALWAYS_YES, cfg.always_yes_count),
        (MatcherArchetype.LUCKY_NEW, cfg.lucky_new_count),
        (MatcherArchetype.CONTEXT_SPECIALIST, cfg.context_specialist_count),
        (MatcherArchetype.DRIFTING, cfg.drifting_count),
        (MatcherArchetype.CORRELATED_HERD, cfg.correlated_herd_count),
        (MatcherArchetype.RANDOM, cfg.random_count),
    ]
    assigned = sum(count for _, count in specs)
    calibrated_count = max(0, cfg.num_matchers - assigned)
    specs.append((MatcherArchetype.CALIBRATED, calibrated_count))

    matchers: List[Matcher] = []
    idx = 0
    for archetype, count in specs:
        for _ in range(count):
            if idx >= cfg.num_matchers:
                break
            idx += 1
            mid = f"m_{idx:03d}"
            if archetype == MatcherArchetype.CALIBRATED:
                skill = rng.uniform(0.72, 0.88)
                matchers.append(Matcher(matcher_id=mid, archetype=archetype, skill=skill))
            elif archetype == MatcherArchetype.CONTEXT_SPECIALIST:
                pref = rng.choice(cfg.contexts)
                matchers.append(
                    Matcher(
                        matcher_id=mid,
                        archetype=archetype,
                        skill=0.85,
                        preferred_context=pref,
                    )
                )
            elif archetype == MatcherArchetype.DRIFTING:
                drift_step = int(cfg.num_pairs * rng.uniform(0.4, 0.6))
                matchers.append(
                    Matcher(
                        matcher_id=mid,
                        archetype=archetype,
                        skill=0.85,
                        drift_at_step=drift_step,
                        post_drift_skill=0.30,
                    )
                )
            elif archetype == MatcherArchetype.LUCKY_NEW:
                matchers.append(Matcher(matcher_id=mid, archetype=archetype, skill=0.50))
            elif archetype == MatcherArchetype.CORRELATED_HERD:
                matchers.append(Matcher(matcher_id=mid, archetype=archetype, skill=0.55))
            else:
                matchers.append(Matcher(matcher_id=mid, archetype=archetype, skill=0.50))
    return matchers


def _matcher_vote(
    matcher: Matcher,
    pair: Pair,
    pair_idx: int,
    herd_mistake: bool,
    rng: random.Random,
) -> bool:
    """Simulate a matcher's Yes/No vote for a pair."""
    truth = bool(pair.true_accepted) if pair.true_accepted is not None else (
        rng.random() < pair.base_acceptance_prob
    )
    arch = matcher.archetype

    if arch == MatcherArchetype.ALWAYS_NO:
        return False
    if arch == MatcherArchetype.ALWAYS_YES:
        return True
    if arch == MatcherArchetype.RANDOM:
        return rng.random() < 0.5
    if arch == MatcherArchetype.LUCKY_NEW:
        # Lucky on their first few votes, then average
        return truth if rng.random() < 0.85 else not truth
    if arch == MatcherArchetype.CONTEXT_SPECIALIST:
        eff_skill = matcher.skill if pair.context == matcher.preferred_context else 0.45
        return truth if rng.random() < eff_skill else not truth
    if arch == MatcherArchetype.DRIFTING:
        eff_skill = (
            matcher.post_drift_skill
            if matcher.drift_at_step is not None and pair_idx >= matcher.drift_at_step
            else matcher.skill
        )
        return truth if rng.random() < (eff_skill or 0.5) else not truth
    if arch == MatcherArchetype.CORRELATED_HERD:
        if herd_mistake:
            return not truth
        return truth if rng.random() < matcher.skill else not truth

    # CALIBRATED
    return truth if rng.random() < matcher.skill else not truth


def generate_simulation_data(
    cfg: SimulationConfig,
) -> Tuple[List[Pair], List[Matcher], List[Event]]:
    """Generate pairs, matchers, and chronological events with delays & missing feedback."""
    rng = random.Random(cfg.seed)
    matchers = _build_matchers(cfg, rng)
    pairs: List[Pair] = []
    events: List[Event] = []

    for i in range(cfg.num_pairs):
        pair_id = f"p_{i + 1:05d}"
        context = rng.choice(cfg.contexts)
        # Slight context variation around base_acceptance_rate
        base_p = min(0.95, max(0.05, cfg.base_acceptance_rate + rng.uniform(-0.04, 0.04)))
        is_missing = rng.random() < cfg.missing_feedback_rate
        true_accepted = None if is_missing else (rng.random() < base_p)

        created_at = i * 10
        intro_at = created_at + rng.randint(1, 5)
        decision_at = None if is_missing else intro_at + rng.randint(1, cfg.max_decision_delay)

        pair = Pair(
            pair_id=pair_id,
            context=context,
            base_acceptance_prob=base_p,
            true_accepted=true_accepted,
            created_at=created_at,
            intro_at=intro_at,
            decision_at=decision_at,
        )
        pairs.append(pair)

        # Introduction event
        events.append(
            Event(
                event_id=f"intro_{pair_id}",
                timestamp=intro_at,
                event_type=EventType.INTRODUCTION,
                pair_id=pair_id,
                context=context,
            )
        )

        # Decision event (omitted if feedback is missing)
        if decision_at is not None and true_accepted is not None:
            events.append(
                Event(
                    event_id=f"dec_{pair_id}",
                    timestamp=decision_at,
                    event_type=EventType.DECISION,
                    pair_id=pair_id,
                    accepted=true_accepted,
                    context=context,
                )
            )

        # Sample matchers to vote on this pair
        herd_mistake = rng.random() < 0.30
        for m in matchers:
            if m.archetype == MatcherArchetype.LUCKY_NEW:
                # New matchers only vote on a handful of pairs (5-10)
                if rng.random() > (8.0 / max(1, cfg.num_pairs)):
                    continue
            elif rng.random() > 0.25:
                continue

            vote_ts = created_at + rng.randint(0, 3)
            vote_val = _matcher_vote(m, pair, i, herd_mistake, rng)
            ev = Event(
                event_id=f"vote_{pair_id}_{m.matcher_id}",
                timestamp=vote_ts,
                event_type=EventType.VOTE,
                pair_id=pair_id,
                matcher_id=m.matcher_id,
                vote=vote_val,
                context=context,
            )
            events.append(ev)

            # Inject occasional duplicate event to verify idempotency
            if rng.random() < 0.01:
                events.append(ev)

    # Sort chronologically; tie-break: VOTE -> INTRODUCTION -> DECISION
    order = {EventType.VOTE: 0, EventType.INTRODUCTION: 1, EventType.DECISION: 2}
    events.sort(key=lambda e: (e.timestamp, order[e.event_type], e.event_id))
    return pairs, matchers, events
