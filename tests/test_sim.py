"""Tests for the independent timeline simulation itself (before it is trusted
to validate the closed forms).
"""

import unittest

from layerpipe.cost import evaluate
from layerpipe.model import Device, Layer, Problem
from layerpipe.sim import simulate


def line(a_cost, b_cost, handoff_s, max_buffers=2, link_latency_s=0.0):
    """Two layers with a single cut; encode handoff via payload and link."""
    payload = 1_000_000
    link = 1e9 if handoff_s == 0 else payload / handoff_s
    p = Problem(
        Device("A", "row", link),
        Device("B", "row", link),
        (Layer(a_cost, payload), Layer(b_cost, 0)),
        {},
        link_latency_s=link_latency_s,
        max_buffers=max_buffers,
    )
    return p


class SimulatorSanityTests(unittest.TestCase):
    def test_first_output_is_sum_of_stages(self):
        p = line(2.0, 3.0, 1.0)
        sim = simulate(p, 1, 1, micro_batches=10)
        self.assertAlmostEqual(sim.first_output_s, 6.0)

    def test_depth_one_serialises_the_line(self):
        p = line(2.0, 3.0, 1.0, max_buffers=1)
        sim = simulate(p, 1, 1, micro_batches=50, tail=20)
        self.assertAlmostEqual(sim.steady_state_s, 6.0)

    def test_deep_buffers_reach_max_stage(self):
        p = line(2.0, 3.0, 1.0, max_buffers=4)
        sim = simulate(p, 1, 4, micro_batches=300, tail=100)
        self.assertAlmostEqual(sim.steady_state_s, 3.0)

    def test_link_can_be_the_bottleneck(self):
        p = line(1.0, 1.0, 5.0, max_buffers=6)
        sim = simulate(p, 1, 6, micro_batches=300, tail=100)
        self.assertAlmostEqual(sim.steady_state_s, 5.0)

    def test_no_conversion_means_no_setup(self):
        p = line(1.0, 1.0, 0.5, max_buffers=1)
        plan = evaluate(p, 1, 1)
        self.assertEqual(plan.handoff.setup_once_s, 0.0)
        self.assertAlmostEqual(plan.first_output_s, 1.0 + 0.5 + 1.0)

    def test_latency_enters_handoff(self):
        # handoff_s == 0 makes the link huge, so transfer is ~0 and only
        # latency remains (plus a negligible payload-transfer term).
        p = line(1.0, 1.0, 0.0, max_buffers=2, link_latency_s=0.25)
        plan = evaluate(p, 1, 2)
        self.assertAlmostEqual(plan.handoff.recurring_s, 0.251)
        sim = simulate(p, 1, 2, micro_batches=100, tail=40)
        # depth 2 cannot hide latency fully: (a + h + b) / 2 dominates
        self.assertAlmostEqual(sim.steady_state_s, (1.0 + 0.251 + 1.0) / 2, places=6)

    def test_simulation_agrees_at_depth_one_with_no_overlap(self):
        # d=1 -> no overlap -> per-token cost = a+h+b exactly
        p = line(2.0, 3.0, 1.5, max_buffers=1)
        sim = simulate(p, 1, 1, micro_batches=40, tail=20)
        self.assertAlmostEqual(sim.steady_state_s, 2.0 + 3.0 + 1.5)

    def test_long_run_throughput_is_constant(self):
        p = line(2.0, 3.0, 1.0, max_buffers=2)
        early = simulate(p, 1, 2, micro_batches=40, tail=20)
        late = simulate(p, 1, 2, micro_batches=800, tail=200)
        self.assertAlmostEqual(early.steady_state_s, late.steady_state_s, places=7)


if __name__ == "__main__":
    unittest.main()
