"""Core data model for the two-device, layout-aware layer pipeline planner.

The deployment modelled here:

* one model split into ``N`` layers, pipelined across exactly two virtual
  accelerators (no tensor parallelism, no redundancy);
* each device has a native activation layout (for example ``"row"`` or
  ``"col"``); an activation produced in one layout and consumed in the other
  must be converted;
* one cut point ``k``: layers ``[0, k)`` run on device A, layers ``[k, N)`` on
  device B.  Intra-stage boundaries are local and free.  The single remote
  boundary after layer ``k-1`` is the only place where transfer, layout
  conversion and handoff buffering happen.

All costs are seconds and all sizes bytes; ``MB = 1_000_000`` bytes.

Layout simplification that keeps the search honest without exploding state:
``Layer.output_layout`` describes the layout of the activation *as it leaves
that layer*, and it is only consulted when the layer sits on the cut.  A layer
inside a stage emits its device's native layout (any local relayout is folded
into its compute cost).  This is documented on :class:`Layer` and enforced by
:meth:`Problem.boundary`, which only reads the layer immediately before the cut.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional

MB = 1_000_000


class ConversionUnavailable(Exception):
    """A required layout conversion cannot be served.

    Raised when the layout pair has no registered :class:`Conversion`, when
    conversions are disabled, or when conversion scratch does not fit the buffer
    budget.  The planner treats any of these as "this split is dead"; reports
    keep the reason.
    """

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Device:
    """A virtual accelerator.

    ``layout`` is the device's native activation layout.  ``link_bytes_per_s``
    is the one-way bandwidth of its channel toward the peer; the handoff uses
    the slower of the two channels, because a transfer crosses both.  Slow down
    either channel and every remote handoff feels it.

    ``cost_scale`` multiplies every layer's base ``cost_s`` when that layer runs
    here: ``1.0`` is the reference speed, ``1.2`` means 20 % slower.  It is what
    lets "re-split the layers" change total compute, not just handoff size.
    """

    name: str
    layout: str
    link_bytes_per_s: float
    cost_scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("device needs a name")
        if not self.layout:
            raise ValueError(f"device {self.name!r} needs a layout")
        if self.link_bytes_per_s <= 0:
            raise ValueError(f"device {self.name!r} has non-positive link bandwidth")
        if self.cost_scale <= 0:
            raise ValueError(f"device {self.name!r} has non-positive cost_scale")


@dataclass(frozen=True)
class Layer:
    """One model layer.

    ``cost_s`` is its compute time on the reference device; the owning device's
    ``cost_scale`` multiplies it.  ``bytes_out`` is the activation size the
    layer emits — used only when the layer is the last one before the cut.

    ``output_layout`` overrides the device's native layout for this layer's
    output.  It matters **only when this layer sits on the cut**, which lets a
    producer on a ``"row"`` device emit a ``"col"`` activation and make the
    handoff conversion-free (or, with a different override, force one).  For
    layers inside a stage it is ignored; see the module docstring.
    """

    cost_s: float
    bytes_out: int
    output_layout: Optional[str] = None

    def __post_init__(self) -> None:
        if self.cost_s < 0:
            raise ValueError("layer cost must be non-negative")
        if self.bytes_out < 0:
            raise ValueError("layer activation size must be non-negative")


@dataclass(frozen=True)
class Conversion:
    """Cost to turn an activation from one layout into the other.

    ``setup_s`` is a one-time cost (allocating/packing the conversion path) paid
    once before the first token.  ``per_mb_s`` is paid for every micro-batch
    that crosses the cut.  Conversion is serialised with the transfer, so both
    land inside the handoff stage.
    """

    setup_s: float
    per_mb_s: float

    def __post_init__(self) -> None:
        if self.setup_s < 0 or self.per_mb_s < 0:
            raise ValueError("conversion costs must be non-negative")

    def cost_s(self, nbytes: int) -> float:
        return self.setup_s + self.per_mb_s * (nbytes / MB)


@dataclass(frozen=True)
class Boundary:
    """Everything static about the cut at ``split``.

    ``split == 0`` (all layers on B) and ``split == N`` (all layers on A) are
    single-device plans: ``remote=False``, no payload, no conversion.  An
    internal split is remote and carries the activation emitted by layer
    ``split - 1``.
    """

    index: int  # first layer on device B
    activation_bytes: int
    producer_layout: str
    consumer_layout: str
    conversion: Optional[Conversion] = None
    remote: bool = True

    @property
    def needs_conversion(self) -> bool:
        return self.remote and self.producer_layout != self.consumer_layout


@dataclass(frozen=True)
class Problem:
    """Inputs to the planner.

    Plans are searched over ``split`` in ``[1, N-1]`` (both devices get at least
    one layer) unless ``allow_single_device`` is set, which adds ``split=0`` and
    ``split=N`` as baselines.

    ``buffer_budget_bytes`` bounds handoff buffering.  One in-flight micro-batch
    occupies one slot.  A conversion needs one extra scratch slot held for the
    duration of a handoff, so ``b`` in-flight slots need ``(b + 1)`` slots' worth
    of bytes when converting, ``b`` slots' worth otherwise.  ``max_buffers`` caps
    the depth even when bytes are plentiful.  Buffer depth never changes
    first-output latency (the first token is serial anyway) but it changes
    steady-state throughput, which is why "just add buffers" is a real answer to
    a slower channel.
    """

    device_a: Device
    device_b: Device
    layers: tuple[Layer, ...]
    conversions: dict[tuple[str, str], Conversion]
    link_latency_s: float = 0.0
    buffer_budget_bytes: Optional[int] = None
    allow_conversion: bool = True
    allow_single_device: bool = False
    max_buffers: int = 2

    def __post_init__(self) -> None:
        if len(self.layers) < 2:
            raise ValueError("need at least two layers")
        if self.device_a.name == self.device_b.name:
            raise ValueError("the two devices need distinct names")
        if self.link_latency_s < 0:
            raise ValueError("link latency must be non-negative")
        if self.buffer_budget_bytes is not None and self.buffer_budget_bytes < 0:
            raise ValueError("buffer budget must be non-negative")
        if self.max_buffers < 1:
            raise ValueError("max_buffers must be at least 1")
        for pair, conv in self.conversions.items():
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"conversion key must be a (from, to) pair: {pair!r}")
            if not isinstance(conv, Conversion):
                raise ValueError(f"conversion for {pair!r} must be a Conversion")

    # -- geometry -----------------------------------------------------------
    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def effective_link_bytes_per_s(self) -> float:
        """A handoff crosses both channels; the slower one sets the rate."""
        return min(self.device_a.link_bytes_per_s, self.device_b.link_bytes_per_s)

    def conversion_for(self, producer: str, consumer: str) -> Optional[Conversion]:
        """Conversion needed between two layouts, or ``None`` if identical."""
        if producer == consumer:
            return None
        if not self.allow_conversion:
            raise ConversionUnavailable(
                f"layouts {producer!r} -> {consumer!r} differ but conversion is disabled"
            )
        try:
            return self.conversions[(producer, consumer)]
        except KeyError:
            raise ConversionUnavailable(
                f"layouts {producer!r} -> {consumer!r} differ but no conversion is registered"
            ) from None

    def boundary(self, split: int) -> Boundary:
        if not 0 <= split <= self.n_layers:
            raise ValueError(f"split {split} outside [0, {self.n_layers}]")
        if split in (0, self.n_layers):
            return Boundary(
                index=split,
                activation_bytes=0,
                producer_layout=self.device_a.layout,
                consumer_layout=self.device_a.layout,
                conversion=None,
                remote=False,
            )
        producer = self.layers[split - 1].output_layout or self.device_a.layout
        consumer = self.device_b.layout
        conversion = self.conversion_for(producer, consumer)
        return Boundary(
            index=split,
            activation_bytes=self.layers[split - 1].bytes_out,
            producer_layout=producer,
            consumer_layout=consumer,
            conversion=conversion,
            remote=True,
        )

    def candidate_splits(self) -> list[int]:
        internal = list(range(1, self.n_layers))
        if not self.allow_single_device:
            return internal
        return [0, *internal, self.n_layers]

    def stage_costs(self, split: int) -> tuple[float, float]:
        """(stage-A compute, stage-B compute) when ``split`` layers sit on A."""
        a = sum(l.cost_s for l in self.layers[:split]) * self.device_a.cost_scale
        b = sum(l.cost_s for l in self.layers[split:]) * self.device_b.cost_scale
        return a, b

    def with_link_speed(self, device_name: str, bytes_per_s: float) -> "Problem":
        """Copy of the problem with one device's channel slowed (or sped)."""
        if bytes_per_s <= 0:
            raise ValueError("link bandwidth must be positive")
        if device_name == self.device_a.name:
            return dataclasses.replace(
                self,
                device_a=dataclasses.replace(self.device_a, link_bytes_per_s=bytes_per_s),
            )
        if device_name == self.device_b.name:
            return dataclasses.replace(
                self,
                device_b=dataclasses.replace(self.device_b, link_bytes_per_s=bytes_per_s),
            )
        raise KeyError(f"unknown device {device_name!r}")

    def with_buffer_budget(self, nbytes: Optional[int]) -> "Problem":
        return dataclasses.replace(self, buffer_budget_bytes=nbytes)

    def replace(self, **changes) -> "Problem":
        return dataclasses.replace(self, **changes)
