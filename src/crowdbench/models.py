"""Core data models for CrowdBench."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class MatcherArchetype(str, Enum):
    ALWAYS_NO = "always_no"
    ALWAYS_YES = "always_yes"
    CALIBRATED = "calibrated"
    LUCKY_NEW = "lucky_new"
    CONTEXT_SPECIALIST = "context_specialist"
    DRIFTING = "drifting"
    CORRELATED_HERD = "correlated_herd"
    RANDOM = "random"


class EventType(str, Enum):
    VOTE = "vote"
    INTRODUCTION = "introduction"
    DECISION = "decision"


@dataclass(frozen=True)
class Pair:
    pair_id: str
    context: str
    base_acceptance_prob: float
    true_accepted: Optional[bool]  # None if feedback is missing
    created_at: int
    intro_at: Optional[int]
    decision_at: Optional[int]


@dataclass(frozen=True)
class Matcher:
    matcher_id: str
    archetype: MatcherArchetype
    skill: float
    preferred_context: Optional[str] = None
    drift_at_step: Optional[int] = None
    post_drift_skill: Optional[float] = None


@dataclass(frozen=True)
class Event:
    event_id: str
    timestamp: int
    event_type: EventType
    pair_id: str
    matcher_id: Optional[str] = None
    vote: Optional[bool] = None  # True = Yes, False = No
    accepted: Optional[bool] = None  # True = Accepted, False = Rejected
    context: Optional[str] = None


@dataclass
class SimulationConfig:
    seed: int = 42
    num_pairs: int = 1500
    num_matchers: int = 200
    base_acceptance_rate: float = 0.20  # 80% do not match -> always-No = 80% raw accuracy
    missing_feedback_rate: float = 0.15
    max_decision_delay: int = 50
    prior_strength: float = 10.0  # Neutral starting pseudo-counts for shrinkage
    eval_split_ratio: float = 0.7  # Train/learn on earlier 70%, evaluate on later 30%
    contexts: tuple[str, ...] = ("tech", "creative", "finance", "academic")
    # Archetype proportions (will be normalized)
    always_no_count: int = 10
    always_yes_count: int = 10
    lucky_new_count: int = 15
    context_specialist_count: int = 25
    drifting_count: int = 20
    correlated_herd_count: int = 25
    random_count: int = 15
    # Remaining matchers are calibrated


@dataclass
class MatcherScoreSnapshot:
    matcher_id: str
    archetype: str
    timestamp: int
    total_votes: int
    resolved_votes: int
    tp: int
    fp: int
    tn: int
    fn: int
    raw_accuracy: float
    balanced_accuracy_unadjusted: float
    balanced_accuracy: float
    balanced_accuracy_ci_low: float
    balanced_accuracy_ci_high: float
    value_beyond_baseline: float  # Brier skill score / log-loss lift over base rate
    uncertainty: float  # Half-width of 95% Wilson/normal interval
