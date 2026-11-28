"""Two-device, layout-aware layer-pipeline planner.

Public API::

    from layerpipe import Device, Layer, Conversion, Problem
    from layerpipe import Objective, evaluate, enumerate_plans
    from layerpipe import compare_objectives, analyse_slowdown, simulate

See :mod:`layerpipe.model` for the data model, :mod:`layerpipe.cost` for the
objectives and exhaustive search, :mod:`layerpipe.sim` for the independent
timeline check, and :mod:`layerpipe.plan` for the
"add buffers vs. re-split" strategy comparison.
"""

from .model import Boundary, Conversion, ConversionUnavailable, Device, Layer, MB, Problem
from .cost import (
    HandoffCost,
    Objective,
    Plan,
    Rejected,
    Report,
    enumerate_plans,
    evaluate,
    max_depth,
    minimal_sufficient_depth,
    max_slots,
    split_table,
)
from .plan import (
    ObjectiveComparison,
    SlowdownAnalysis,
    Strategy,
    StrategyComparison,
    analyse,
    analyse_slowdown,
    compare_objectives,
)
from .example import ExampleConfig, build_example
from .sim import SimResult, simulate, validate

__all__ = [
    "Boundary",
    "Conversion",
    "ConversionUnavailable",
    "Device",
    "ExampleConfig",
    "HandoffCost",
    "Layer",
    "MB",
    "Objective",
    "ObjectiveComparison",
    "Plan",
    "Problem",
    "Rejected",
    "Report",
    "SimResult",
    "SlowdownAnalysis",
    "Strategy",
    "StrategyComparison",
    "analyse",
    "analyse_slowdown",
    "build_example",
    "compare_objectives",
    "enumerate_plans",
    "evaluate",
    "max_depth",
    "minimal_sufficient_depth",
    "max_slots",
    "simulate",
    "split_table",
    "validate",
]
