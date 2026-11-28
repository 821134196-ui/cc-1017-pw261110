"""Tests for the "add buffers vs. move the cut" strategy comparison."""

import unittest

from layerpipe.cost import Objective, enumerate_plans, evaluate
from layerpipe.example import build_example
from layerpipe.plan import Strategy, analyse, analyse_slowdown, compare_objectives


class InvariantTests(unittest.TestCase):
    def setUp(self):
        self.p = build_example()

    def test_buffers_never_improve_first_output(self):
        for incumbent in [(k, 1) for k in range(1, self.p.n_layers)]:
            cmp = analyse(self.p, Objective.FIRST_OUTPUT, incumbent)
            self.assertAlmostEqual(
                cmp.buffer_only.first_output_s, cmp.baseline.first_output_s, places=12
            )

    def test_steady_state_never_worse_with_deeper_buffers(self):
        for incumbent in [(k, 1) for k in range(1, self.p.n_layers)]:
            cmp = analyse(self.p, Objective.STEADY_STATE, incumbent)
            self.assertLessEqual(
                cmp.buffer_only.steady_state_s, cmp.baseline.steady_state_s + 1e-12
            )

    def test_gains_are_non_negative(self):
        for incumbent in [(3, 1), (6, 2), (8, 1)]:
            for objective in (Objective.FIRST_OUTPUT, Objective.STEADY_STATE):
                cmp = analyse(self.p, objective, incumbent)
                self.assertGreaterEqual(cmp.gain_of(Strategy.BUFFERS), -1e-12)

    def test_incumbent_at_optimum_leaves_nothing_on_table(self):
        best = enumerate_plans(self.p, Objective.STEADY_STATE).best
        cmp = analyse(self.p, Objective.STEADY_STATE, (best.split, best.depth))
        self.assertEqual(cmp.winner, Strategy.UNCHANGED)
        self.assertAlmostEqual(cmp.headroom_s(), 0.0, places=12)

    def test_global_best_matches_exhaustive_report(self):
        report = enumerate_plans(self.p, Objective.STEADY_STATE)
        cmp = analyse(self.p, Objective.STEADY_STATE, (8, 1))
        self.assertAlmostEqual(cmp.global_best.steady_state_s, report.best.steady_state_s)
        self.assertEqual(cmp.global_best.split, report.best.split)


class NoIncumbentTests(unittest.TestCase):
    def test_analysis_without_incumbent_is_unchanged(self):
        cmp = compare_objectives(build_example())
        self.assertEqual(cmp.first_output.winner, Strategy.UNCHANGED)
        self.assertEqual(cmp.steady_state.winner, Strategy.UNCHANGED)


class SlowdownDisagreementTests(unittest.TestCase):
    """The documented scenario: a slowed channel makes the two objectives
    endorse different repair strategies."""

    def setUp(self):
        self.p = build_example()

    def test_buffers_never_improve_first_output_invariant(self):
        cmp = analyse(self.p, Objective.FIRST_OUTPUT, (8, 1))
        self.assertEqual(cmp.winner, Strategy.UNCHANGED)

    def test_first_output_says_resplit_and_steady_state_says_buffers(self):
        analysis = analyse_slowdown(self.p, device="A", factor=20)
        self.assertEqual(analysis.after.first_output.winner, Strategy.RESPLIT)
        self.assertEqual(analysis.after.steady_state.winner, Strategy.BUFFERS)
        self.assertTrue(analysis.after.disagree)

    def test_first_output_resplit_reduces_bytes_across_the_slow_channel(self):
        analysis = analyse_slowdown(self.p, device="A", factor=20)
        before = analysis.after.first_output.baseline
        after = analysis.after.first_output.resplit
        self.assertLess(
            after.boundary.activation_bytes, before.boundary.activation_bytes
        )

    def test_buffers_leave_first_output_untouched(self):
        analysis = analyse_slowdown(self.p, device="A", factor=20)
        cmp = analysis.after.first_output
        self.assertEqual(cmp.buffer_only.split, cmp.baseline.split)
        self.assertAlmostEqual(
            cmp.buffer_only.first_output_s, cmp.baseline.first_output_s, places=12
        )

    def test_first_output_gain_is_real(self):
        analysis = analyse_slowdown(self.p, device="A", factor=20)
        cmp = analysis.after.first_output
        self.assertGreater(cmp.gain_of(Strategy.RESPLIT), 0.010)
        self.assertEqual(cmp.gain_of(Strategy.BUFFERS), 0.0)


class LinkBottleneckTests(unittest.TestCase):
    """When the slowed link is the floor, buffers hit a hard limit and only
    moving the cut helps — both objectives then agree on re-splitting."""

    def test_extreme_slowdown_makes_both_resplit(self):
        # 100x, not 200x: at 200x every cut's link term exceeds the stages and
        # the balanced cut itself moves; at 100x the incumbent cut's link floor
        # exceeds its stages while another cut remains stage-bound.
        p = build_example().replace(max_buffers=4)
        analysis = analyse_slowdown(p, device="A", factor=100)
        self.assertEqual(analysis.after.first_output.winner, Strategy.RESPLIT)
        self.assertEqual(analysis.after.steady_state.winner, Strategy.RESPLIT)
        cmp = analysis.after.steady_state
        self.assertGreater(
            cmp.buffer_only.handoff.recurring_s,
            max(cmp.buffer_only.stage_a_s, cmp.buffer_only.stage_b_s),
        )
        self.assertGreater(
            cmp.resplit.steady_state_s, 0.0
        )

    def test_buffer_limit_is_the_link_floor(self):
        p = build_example().replace(max_buffers=4)
        slowed = p.with_link_speed("A", 4e9 / 100)
        k = 6
        shallow = evaluate(slowed, k, 1)
        deep = evaluate(slowed, k, 3)
        self.assertGreater(shallow.steady_state_s, deep.steady_state_s)
        self.assertAlmostEqual(deep.steady_state_s, deep.handoff.recurring_s)


class ExplicitIncumbentTests(unittest.TestCase):
    def test_explicit_incumbent_is_respected(self):
        p = build_example()
        cmp = analyse(p, Objective.STEADY_STATE, (8, 1))
        self.assertEqual(cmp.baseline.split, 8)
        self.assertEqual(cmp.baseline.depth, 1)

    def test_infeasible_incumbent_raises(self):
        p = build_example()
        with self.assertRaises(ValueError):
            analyse(p, Objective.STEADY_STATE, (9, 4))  # depth 4 needs 5 slots

    def test_incumbent_depth_is_kept_for_resplit_candidates(self):
        p = build_example()
        cmp = analyse(p, Objective.STEADY_STATE, (3, 1))
        self.assertIsNotNone(cmp.resplit)
        self.assertEqual(cmp.resplit.depth, 1)

    def test_relative_gain_is_fraction(self):
        p = build_example()
        cmp = analyse(p, Objective.STEADY_STATE, (6, 1))
        self.assertGreater(cmp.relative_gain(), 0.0)
        self.assertLess(cmp.relative_gain(), 1.0)


class SlowdownMechanicsTests(unittest.TestCase):
    def test_factor_applied_to_the_right_device(self):
        p = build_example()
        analysis = analyse_slowdown(p, device="B", factor=20)
        self.assertEqual(analysis.problem_after.device_b.link_bytes_per_s, 4e9 / 20)
        self.assertEqual(analysis.problem_after.device_a.link_bytes_per_s, 4e9)

    def test_effective_link_is_slowest_channel(self):
        p = build_example()
        analysis = analyse_slowdown(p, device="B", factor=20)
        self.assertAlmostEqual(
            analysis.problem_after.effective_link_bytes_per_s(), 4e9 / 20
        )

    def test_new_speed_overrides_factor(self):
        p = build_example()
        analysis = analyse_slowdown(p, device="A", new_bytes_per_s=1e8)
        self.assertEqual(analysis.problem_after.device_a.link_bytes_per_s, 1e8)


if __name__ == "__main__":
    unittest.main()
