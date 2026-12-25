"""Automated tests for CrowdBench."""

import unittest

from src.crowdbench.generator import generate_simulation_data
from src.crowdbench.models import MatcherArchetype, SimulationConfig
from src.crowdbench.replay import replay_events


class TestCrowdBench(unittest.TestCase):
    def test_accuracy_trap_always_no(self) -> None:
        """Always-No gets ~80% raw accuracy but 50% unadjusted balanced accuracy."""
        cfg = SimulationConfig(seed=42, num_pairs=1500, base_acceptance_rate=0.20)
        _, matchers, events = generate_simulation_data(cfg)
        result = replay_events(matchers, events, cfg)

        always_no = [
            s for s in result.final_snapshots if s.archetype == MatcherArchetype.ALWAYS_NO.value
        ]
        self.assertTrue(len(always_no) > 0)
        avg_raw = sum(s.raw_accuracy for s in always_no) / len(always_no)
        avg_bal_unadj = sum(s.balanced_accuracy_unadjusted for s in always_no) / len(always_no)

        self.assertAlmostEqual(avg_raw, 0.80, delta=0.05)
        self.assertAlmostEqual(avg_bal_unadj, 0.50, delta=0.01)

    def test_reliability_and_missing_feedback(self) -> None:
        """New matchers show higher uncertainty; missing feedback is not counted as rejection."""
        cfg = SimulationConfig(seed=7, num_pairs=1200, missing_feedback_rate=0.20)
        _, matchers, events = generate_simulation_data(cfg)
        result = replay_events(matchers, events, cfg)

        self.assertGreater(result.unresolved_pairs, 0)
        self.assertGreater(result.duplicate_events_ignored, 0)

        lucky = [
            s for s in result.final_snapshots if s.archetype == MatcherArchetype.LUCKY_NEW.value
        ]
        calibrated = [
            s for s in result.final_snapshots if s.archetype == MatcherArchetype.CALIBRATED.value
        ]
        avg_unc_lucky = sum(s.uncertainty for s in lucky) / len(lucky)
        avg_unc_cal = sum(s.uncertainty for s in calibrated) / len(calibrated)
        self.assertGreater(avg_unc_lucky, avg_unc_cal)

    def test_prediction_quality_later_pairs(self) -> None:
        """Earlier votes improve predictions on later pairs."""
        cfg = SimulationConfig(seed=123, num_pairs=1500, base_acceptance_rate=0.20)
        _, matchers, events = generate_simulation_data(cfg)
        result = replay_events(matchers, events, cfg)

        self.assertGreater(result.later_eval_lift, 0.0)
        calibrated = [
            s for s in result.final_snapshots if s.archetype == MatcherArchetype.CALIBRATED.value
        ]
        avg_vbb = sum(s.value_beyond_baseline for s in calibrated) / len(calibrated)
        self.assertGreater(avg_vbb, 0.0)

    def test_repeatability_fixed_seed(self) -> None:
        """Fixed random seeds reproduce identical results."""
        cfg = SimulationConfig(seed=99, num_pairs=1000)
        _, m1, e1 = generate_simulation_data(cfg)
        r1 = replay_events(m1, e1, cfg)

        _, m2, e2 = generate_simulation_data(cfg)
        r2 = replay_events(m2, e2, cfg)

        self.assertEqual(r1.final_snapshots, r2.final_snapshots)
        self.assertEqual(r1.later_eval_lift, r2.later_eval_lift)


if __name__ == "__main__":
    unittest.main()
