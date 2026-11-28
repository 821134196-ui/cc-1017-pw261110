"""Tests for the data model: layouts, cut geometry, conversions, devices."""

import unittest

from layerpipe.model import (
    Conversion,
    ConversionUnavailable,
    Device,
    Layer,
    Problem,
)


def simple_problem(**overrides):
    layers = tuple(Layer(0.01, (i + 2) * 1_000_000) for i in range(6))
    kwargs = dict(
        device_a=Device("A", "row", 4e9),
        device_b=Device("B", "col", 4e9),
        layers=layers,
        conversions={("row", "col"): Conversion(1e-3, 2e-4)},
    )
    kwargs.update(overrides)
    return Problem(**kwargs)


class DeviceTests(unittest.TestCase):
    def test_rejects_bad_bandwidth(self):
        with self.assertRaises(ValueError):
            Device("A", "row", 0)

    def test_rejects_bad_scale(self):
        with self.assertRaises(ValueError):
            Device("A", "row", 1e9, cost_scale=0)

    def test_effective_link_is_slower_channel(self):
        p = simple_problem(device_b=Device("B", "col", 1e9))
        self.assertEqual(p.effective_link_bytes_per_s(), 1e9)

    def test_effective_link_uses_both(self):
        p = simple_problem(device_a=Device("A", "row", 1e9), device_b=Device("B", "col", 2e9))
        self.assertEqual(p.effective_link_bytes_per_s(), 1e9)


class LayerTests(unittest.TestCase):
    def test_rejects_negative_cost_or_bytes(self):
        with self.assertRaises(ValueError):
            Layer(-1, 10)
        with self.assertRaises(ValueError):
            Layer(1, -10)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.p = simple_problem()

    def test_internal_cut_is_remote_and_carries_producer_bytes(self):
        b = self.p.boundary(3)
        self.assertTrue(b.remote)
        self.assertEqual(b.activation_bytes, self.p.layers[2].bytes_out)
        self.assertEqual(b.producer_layout, "row")
        self.assertEqual(b.consumer_layout, "col")

    def test_matching_layouts_need_no_conversion(self):
        p = simple_problem(device_b=Device("B", "row", 4e9))
        b = p.boundary(2)
        self.assertFalse(b.needs_conversion)
        self.assertIsNone(b.conversion)

    def test_producer_override_makes_cut_conversion_free(self):
        layers = tuple(
            Layer(0.01, 2_000_000, output_layout="col" if i == 2 else None)
            for i in range(6)
        )
        p = simple_problem(layers=layers)
        self.assertIsNone(p.boundary(3).conversion)  # layer 2 is the producer
        self.assertIsNotNone(p.boundary(2).conversion)  # layer 1 emits A's native

    def test_conversion_disabled_raises(self):
        p = simple_problem(allow_conversion=False)
        with self.assertRaises(ConversionUnavailable):
            p.boundary(2)

    def test_missing_conversion_entry_raises(self):
        p = simple_problem(conversions={})
        with self.assertRaises(ConversionUnavailable):
            p.boundary(2)

    def test_single_device_boundaries_have_no_payload(self):
        p = simple_problem(allow_single_device=True)
        for k in (0, p.n_layers):
            b = p.boundary(k)
            self.assertFalse(b.remote)
            self.assertEqual(b.activation_bytes, 0)
            self.assertFalse(b.needs_conversion)

    def test_boundary_index_out_of_range(self):
        with self.assertRaises(ValueError):
            self.p.boundary(self.p.n_layers + 1)


class CandidateTests(unittest.TestCase):
    def test_internal_splits_by_default(self):
        p = simple_problem()
        self.assertEqual(p.candidate_splits(), [1, 2, 3, 4, 5])

    def test_single_device_baselines_optional(self):
        p = simple_problem(allow_single_device=True)
        splits = p.candidate_splits()
        self.assertEqual(splits[0], 0)
        self.assertEqual(splits[-1], p.n_layers)

    def test_stage_costs_apply_device_scales(self):
        p = simple_problem(device_a=Device("A", "row", 4e9, cost_scale=1.0),
                           device_b=Device("B", "col", 4e9, cost_scale=2.0))
        a, b = p.stage_costs(2)
        self.assertAlmostEqual(a, 0.02)
        self.assertAlmostEqual(b, 0.08)


class MutationTests(unittest.TestCase):
    def test_with_link_speed_keeps_other_fields(self):
        p = simple_problem()
        q = p.with_link_speed("A", 1e9)
        self.assertEqual(q.device_a.link_bytes_per_s, 1e9)
        self.assertEqual(q.device_b, p.device_b)
        self.assertEqual(q.layers, p.layers)

    def test_unknown_device(self):
        with self.assertRaises(KeyError):
            simple_problem().with_link_speed("Z", 1e9)

    def test_with_buffer_budget(self):
        p = simple_problem()
        self.assertIsNone(p.buffer_budget_bytes)
        self.assertEqual(p.with_buffer_budget(10).buffer_budget_bytes, 10)


class ValidationTests(unittest.TestCase):
    def test_needs_two_layers(self):
        with self.assertRaises(ValueError):
            Problem(Device("A", "row", 1e9), Device("B", "col", 1e9), (Layer(1, 1),), {})

    def test_distinct_device_names(self):
        with self.assertRaises(ValueError):
            Problem(Device("A", "row", 1e9), Device("A", "col", 1e9), (Layer(1, 1), Layer(1, 1)), {})

    def test_conversion_mapping_validated(self):
        with self.assertRaises(ValueError):
            Problem(
                Device("A", "row", 1e9),
                Device("B", "col", 1e9),
                (Layer(1, 1), Layer(1, 1)),
                {"row->col": Conversion(0, 0)},
            )


if __name__ == "__main__":
    unittest.main()
