"""Tests for objectives, exhaustive search, buffering constraints, and search
agreement with the independent timeline simulation.
"""

import random
import unittest

from layerpipe.cost import (
    Objective,
    enumerate_plans,
    evaluate,
    max_depth,
    max_slots,
    minimal_sufficient_depth,
    split_table,
)
from layerpipe.model import Conversion, Device, Layer, MB, Problem
from layerpipe.sim import simulate


def make_problem(n, *, bytes_mb=None, cost_s=0.01, a_scale=1.0, b_scale=1.0, **kwargs):
    bytes_mb = bytes_mb or [2] * n
    layers = tuple(Layer(cost_s, int(b * MB)) for b in bytes_mb)
    kwargs.setdefault("device_a", Device("A", "row", 4e9, a_scale))
    kwargs.setdefault("device_b", Device("B", "col", 4e9, b_scale))
    kwargs.setdefault("conversions", {("row", "col"): Conversion(1e-3, 2e-4)})
    kwargs.setdefault("max_buffers", 4)
    return Problem(layers=layers, **kwargs)


class ObjectiveFormulaTests(unittest.TestCase):
    def setUp(self):
        self.p = make_problem(6, bytes_mb=[2, 3, 4, 5, 6, 7])

    def test_first_output_sums_all_compute_and_one_handoff(self):
        plan = evaluate(self.p, 3, 1)
        a, b = self.p.stage_costs(3)
        h = plan.handoff
        expected = a + b + h.setup_once_s + h.transfer_s + h.conversion_per_token_s
        self.assertAlmostEqual(plan.first_output_s, expected, places=12)

    def test_steady_state_is_bottleneck_formula(self):
        plan = evaluate(self.p, 3, 2)
        a, b, h = plan.stage_a_s, plan.stage_b_s, plan.handoff.recurring_s
        expected = max(a, b, h, (a + h + b) / 2)
        self.assertAlmostEqual(plan.steady_state_s, expected, places=12)

    def test_first_output_ignores_depth(self):
        for k in (2, 3, 4):
            shallow = evaluate(self.p, k, 1)
            deep = evaluate(self.p, k, 2)
            self.assertAlmostEqual(shallow.first_output_s, deep.first_output_s, places=12)
            self.assertLessEqual(deep.steady_state_s, shallow.steady_state_s + 1e-12)

    def test_depth_improves_steady_state_monotonically_until_bottleneck(self):
        k = 4
        states = [evaluate(self.p, k, d).steady_state_s for d in range(1, max_depth(self.p, self.p.boundary(k)) + 1)]
        self.assertEqual(states, sorted(states, reverse=True))

    def test_conversion_only_charged_when_layouts_differ(self):
        same = make_problem(4, device_b=Device("B", "row", 4e9))
        plan = evaluate(same, 2, 1)
        self.assertEqual(plan.handoff.conversion_per_token_s, 0.0)
        self.assertEqual(plan.handoff.setup_once_s, 0.0)


class BufferTests(unittest.TestCase):
    def test_bytes_budget_limits_slots(self):
        p = make_problem(4, bytes_mb=[5, 5, 5, 5], buffer_budget_bytes=10 * MB)
        slots = max_slots(p, p.boundary(2))
        self.assertEqual(slots, 2)  # 10 MB / 5 MB per activation

    def test_conversion_reserves_scratch_slot(self):
        p = make_problem(4, bytes_mb=[5, 5, 5, 5], buffer_budget_bytes=10 * MB)
        self.assertEqual(max_depth(p, p.boundary(2)), 1)

    def test_no_scratch_when_layouts_match(self):
        p = make_problem(
            4, bytes_mb=[5, 5, 5, 5], buffer_budget_bytes=10 * MB, device_b=Device("B", "row", 4e9)
        )
        self.assertEqual(max_depth(p, p.boundary(2)), 2)

    def test_budget_too_small_makes_split_infeasible(self):
        p = make_problem(4, bytes_mb=[5, 5, 5, 5], buffer_budget_bytes=4 * MB)
        with self.assertRaises(ValueError):
            evaluate(p, 2)

    def test_max_buffers_caps_budget(self):
        p = make_problem(4, buffer_budget_bytes=100 * MB, max_buffers=3)
        self.assertEqual(max_depth(p, p.boundary(2)), 3 - 1)  # scratch


class SearchTests(unittest.TestCase):
    def test_search_visits_every_internal_split(self):
        p = make_problem(7)
        report = enumerate_plans(p, Objective.STEADY_STATE)
        self.assertEqual(sorted(x.split for x in report.candidates), list(range(1, 7)))
        self.assertEqual(report.rejected, [])

    def test_infeasible_splits_are_reported_not_dropped(self):
        layers = tuple(Layer(0.01, 5 * MB) for _ in range(5))
        conversions = {("row", "col"): Conversion(1e-3, 2e-4)}
        p = Problem(
            Device("A", "row", 4e9),
            Device("B", "col", 4e9),
            layers,
            conversions,
            buffer_budget_bytes=2 * MB,  # too small for any slot
        )
        report = enumerate_plans(p, Objective.STEADY_STATE)
        self.assertIsNone(report.best)
        self.assertEqual(len(report.rejected), 4)
        self.assertTrue(all("buffers" in r.reason for r in report.rejected))

    def test_unconvertible_splits_are_reported(self):
        p = make_problem(3, conversions={})
        report = enumerate_plans(p, Objective.FIRST_OUTPUT)
        self.assertIsNone(report.best)
        self.assertEqual(len(report.rejected), 2)
        self.assertTrue(all("conversion" in r.reason for r in report.rejected))

    def test_first_output_chooses_cheapest_handoff_when_compute_ties(self):
        # Equal devices, equal layer costs: total compute is split-invariant,
        # so first-output minimises the handoff.  Smallest payload in the middle.
        p = make_problem(10, bytes_mb=[6, 5, 4, 1, 5, 6, 7, 8, 20, 7])
        fo = enumerate_plans(p, Objective.FIRST_OUTPUT)
        self.assertEqual(fo.best.split, 4)

    def test_steady_state_chooses_balanced_split_with_enough_buffers(self):
        # Same problem, device B 1.4x slower: per-token optimum wants the stage
        # times close, which is a different cut than the smallest payload.
        p = make_problem(10, bytes_mb=[6, 5, 4, 1, 5, 6, 7, 8, 20, 7], b_scale=1.4)
        ss = enumerate_plans(p, Objective.STEADY_STATE)
        self.assertEqual(ss.best.split, 6)
        self.assertNotEqual(ss.best.split, 4)

    def test_search_is_exhaustive_small_case(self):
        p = make_problem(5, bytes_mb=[3, 2, 9, 4, 6])
        report = enumerate_plans(p, Objective.STEADY_STATE, depths=range(1, 4))
        manual = []
        for k in range(1, 5):
            for d in range(1, 4):
                try:
                    manual.append(evaluate(p, k, d))
                except ValueError:
                    pass
        best_manual = min(manual, key=lambda x: (x.steady_state_s, x.split, x.depth))
        self.assertEqual(report.best.split, best_manual.split)
        self.assertEqual(report.best.depth, best_manual.depth)
        self.assertAlmostEqual(report.best.steady_state_s, best_manual.steady_state_s)

    def test_shallow_policy_pins_depth_one(self):
        p = make_problem(5)
        report = enumerate_plans(p, Objective.STEADY_STATE, depth_policy="shallow")
        self.assertTrue(all(x.depth == 1 for x in report.candidates))

    def test_split_table_skips_infeasibles(self):
        p = make_problem(4, buffer_budget_bytes=6 * MB)  # 2 slots, conversion -> depth 1
        table = split_table(p, Objective.STEADY_STATE)
        self.assertEqual([x.split for x in table], [1, 2, 3])


class MinimalDepthTests(unittest.TestCase):
    def test_first_output_minimal_depth_is_one(self):
        p = make_problem(6, bytes_mb=[2, 3, 4, 5, 6, 7])
        for k in range(1, 6):
            self.assertEqual(
                minimal_sufficient_depth(p, k, Objective.FIRST_OUTPUT), 1
            )

    def test_steady_state_depth_reaches_best(self):
        from layerpipe.example import build_example

        p = build_example()
        k = 6
        d = minimal_sufficient_depth(p, k, Objective.STEADY_STATE)
        best = evaluate(p, k).steady_state_s
        self.assertLessEqual(evaluate(p, k, d).steady_state_s, best + 1e-12)
        if d > 1:
            self.assertGreater(evaluate(p, k, d - 1).steady_state_s, best + 1e-12)

    def test_minimal_depth_never_exceeds_budget(self):
        p = make_problem(4, bytes_mb=[5, 5, 5, 5], buffer_budget_bytes=15 * MB)
        k = 2
        d = minimal_sufficient_depth(p, k, Objective.STEADY_STATE)
        self.assertLessEqual(d, max_depth(p, p.boundary(k)))


class SimulationAgreementTests(unittest.TestCase):
    """The closed forms must agree with an independent timeline simulation."""

    def test_random_geometries(self):
        rng = random.Random(7)
        for _ in range(60):
            a_cost = round(rng.uniform(0.0, 15.0), 3)
            b_cost = round(rng.uniform(0.0, 15.0), 3)
            handoff = round(rng.uniform(0.0, 12.0), 3)
            depth = rng.randint(1, 12)
            payload = 1_000_000
            link = 1e9 if handoff == 0 else payload / handoff
            p = Problem(
                Device("A", "row", link),
                Device("B", "row", link),
                (Layer(a_cost, payload), Layer(b_cost, 0)),
                {},
                max_buffers=depth,
            )
            plan = evaluate(p, 1, depth)
            sim = simulate(p, 1, depth, micro_batches=max(400, 30 * depth), tail=200)
            with self.subTest(a=a_cost, b=b_cost, h=handoff, d=depth):
                self.assertAlmostEqual(sim.first_output_s, plan.first_output_s, places=9)
                self.assertAlmostEqual(sim.steady_state_s, plan.steady_state_s, places=6)

    def test_example_plan_matches_simulation(self):
        from layerpipe.example import build_example

        p = build_example()
        for k in (2, 4, 6, 8):
            plan = evaluate(p, k)
            sim = simulate(p, k, plan.depth, micro_batches=800, tail=200)
            with self.subTest(k=k):
                self.assertAlmostEqual(sim.first_output_s, plan.first_output_s, places=9)
                self.assertAlmostEqual(sim.steady_state_s, plan.steady_state_s, places=6)


if __name__ == "__main__":
    unittest.main()
