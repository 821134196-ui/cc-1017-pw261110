"""Scenario builder for the documented example.

The example is deliberately small: ten layers, one cut, two virtual devices with
different native layouts.  The layer activation sizes are chosen so a split
right after the big ``20 MB`` activation (layer 9) is the cheapest for the
*first* token when nothing is buffered, while the *balanced* split several
layers earlier is the cheapest per token once the pipeline fills.

Nothing here is tuned per-call: it just names the parameters of
:func:`build_example`, so reports and tests share one dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import Conversion, Device, Layer, Problem


@dataclass(frozen=True)
class ExampleConfig:
    """Knobs for :func:`build_example`."""

    layer_cost_s: float = 0.010
    activation_mb: tuple[float, ...] = (6, 5, 4, 1, 5, 6, 7, 8, 20, 7)
    device_a_layout: str = "row"
    device_b_layout: str = "col"
    link_bytes_per_s: float = 4e9
    link_latency_s: float = 1e-6
    device_a_scale: float = 1.0
    device_b_scale: float = 1.4
    conversion_setup_s: float = 1e-3
    conversion_per_mb_s: float = 0.2e-3
    max_buffers: int = 4
    buffer_budget_bytes: int | None = None


def build_example(config: ExampleConfig | None = None) -> Problem:
    cfg = config or ExampleConfig()
    layers = tuple(
        Layer(cost_s=cfg.layer_cost_s, bytes_out=int(mb * 1_000_000))
        for mb in cfg.activation_mb
    )
    conversions = {
        (cfg.device_a_layout, cfg.device_b_layout): Conversion(
            cfg.conversion_setup_s, cfg.conversion_per_mb_s
        ),
        (cfg.device_b_layout, cfg.device_a_layout): Conversion(
            cfg.conversion_setup_s, cfg.conversion_per_mb_s
        ),
    }
    return Problem(
        device_a=Device(
            "A",
            cfg.device_a_layout,
            cfg.link_bytes_per_s,
            cost_scale=cfg.device_a_scale,
        ),
        device_b=Device(
            "B",
            cfg.device_b_layout,
            cfg.link_bytes_per_s,
            cost_scale=cfg.device_b_scale,
        ),
        layers=layers,
        conversions=conversions,
        link_latency_s=cfg.link_latency_s,
        buffer_budget_bytes=cfg.buffer_budget_bytes,
        max_buffers=cfg.max_buffers,
    )


DEFAULT_SLOWDOWN_FACTOR = 20.0
