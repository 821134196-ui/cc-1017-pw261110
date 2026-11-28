"""Closed-form objectives, exhaustive split search, and plan comparison.

Two objectives
--------------

``FIRST_OUTPUT`` (seconds until the **first** token emerges)
    The pipeline starts empty, so the first token pays for everything once::

        stage_a + stage_b + setup + transfer + conversion(per token)
                 \\_______ compute _______/  \\_____ handoff _____/

    Buffer depth does not enter: the first token is alone, so there is nothing
    to overlap.  Handoff ``setup`` is paid once, before anything starts.

``STEADY_STATE`` (seconds per token once the pipeline is full)
    With one cut there are three serial resources per token — stage A, the
    handoff link, stage B — and ``d`` in-flight handoff slots.  The classic
    flow-line result (validated against a timeline simulation in
    :mod:`layerpipe.sim`) is::

        max(a, h, b, (a + h + b) / d)

    where ``h`` is the recurring handoff cost per token (transfer + per-MB
    conversion; the one-off setup is amortised away).  ``d = 1`` means the link
    cannot hold a token while the next is sent, so the whole chain serialises;
    ``d >= 3`` usually buys full overlap and the sum term disappears.

Why the two can disagree
------------------------
``FIRST_OUTPUT`` sums compute, so with equal devices every split has the same
compute total and the winner is the split with the *cheapest single handoff*.
``STEADY_STATE`` takes the *maximum* stage, so the winner is the split that
*balances* stages, even if that cut carries more bytes.  When handoff buffers
are shallow, the sum term ``(a+h+b)/d`` can dominate instead, and then a
shallow pipeline prefers the cheapest cut again.  A slower channel raises ``h``
and moves both objectives' trade-offs, but they move differently — that is the
whole point of reporting both.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional

from .model import Boundary, Conversion, ConversionUnavailable, Problem, MB


class Objective(str, Enum):
    FIRST_OUTPUT = "first_output"
    STEADY_STATE = "steady_state"


@dataclass(frozen=True)
class HandoffCost:
    """Cost of the remote cut, split into one-off and recurring parts."""

    transfer_s: float           # latency + bytes / effective bandwidth
    conversion: Optional[Conversion]
    bytes: int

    @property
    def setup_once_s(self) -> float:
        return self.conversion.setup_s if self.conversion else 0.0

    @property
    def conversion_per_token_s(self) -> float:
        per_mb = self.conversion.per_mb_s if self.conversion else 0.0
        return per_mb * (self.bytes / MB)

    @property
    def recurring_s(self) -> float:
        """Per-token handoff cost charged every micro-batch."""
        return self.transfer_s + self.conversion_per_token_s

    @property
    def first_token_s(self) -> float:
        """One-off + recurring, i.e. what the very first token pays."""
        return self.setup_once_s + self.recurring_s


@dataclass(frozen=True)
class Plan:
    """A split + buffer depth with both objectives evaluated.

    ``slots`` is the total handoff memory slots (in-flight + conversion scratch)
    the plan occupies, for reporting against the byte budget.
    """

    split: int
    depth: int
    n_layers: int
    boundary: Boundary
    stage_a_s: float
    stage_b_s: float
    handoff: HandoffCost
    slots: int

    @property
    def a_layers(self) -> int:
        return self.split

    @property
    def b_layers(self) -> int:
        return self.n_layers - self.split

    @property
    def single_device(self) -> bool:
        return not self.boundary.remote

    @property
    def first_output_s(self) -> float:
        if self.single_device:
            return self.stage_a_s + self.stage_b_s
        return self.stage_a_s + self.stage_b_s + self.handoff.first_token_s

    @property
    def steady_state_s(self) -> float:
        a, b = self.stage_a_s, self.stage_b_s
        h = self.handoff.recurring_s if not self.single_device else 0.0
        return max(a, b, h, (a + h + b) / self.depth)

    def score(self, objective: Objective) -> float:
        return (
            self.first_output_s
            if objective is Objective.FIRST_OUTPUT
            else self.steady_state_s
        )

    def throughput_tokens_per_s(self) -> float:
        return float("inf") if self.steady_state_s == 0 else 1.0 / self.steady_state_s

    def summary(self, objective: Objective) -> str:
        if self.single_device:
            return (
                f"all {self.n_layers} layers on one device "
                f"(first {self.first_output_s * 1e3:.2f} ms, "
                f"steady {self.steady_state_s * 1e3:.2f} ms/token)"
            )
        cut_bytes = self.boundary.activation_bytes / MB
        conv = "none" if self.boundary.conversion is None else "converted"
        return (
            f"split after layer {self.split - 1}: "
            f"A {self.a_layers} layers / {self.stage_a_s * 1e3:.2f} ms, "
            f"B {self.b_layers} layers / {self.stage_b_s * 1e3:.2f} ms, "
            f"handoff {cut_bytes:.1f} MB ({conv}, {self.handoff.recurring_s * 1e3:.2f} ms/token), "
            f"depth {self.depth}, "
            f"first {self.first_output_s * 1e3:.2f} ms, "
            f"steady {self.steady_state_s * 1e3:.2f} ms/token"
        )


@dataclass(frozen=True)
class Rejected:
    split: int
    depth: int
    reason: str


@dataclass
class Report:
    objective: Objective
    best: Optional[Plan]
    candidates: list[Plan]
    rejected: list[Rejected]
    problem: Problem

    def by_split(self) -> dict[int, Plan]:
        return {p.split: p for p in self.candidates}


def _handoff(problem: Problem, boundary: Boundary) -> HandoffCost:
    if not boundary.remote:
        return HandoffCost(transfer_s=0.0, conversion=None, bytes=0)
    transfer = problem.link_latency_s + boundary.activation_bytes / problem.effective_link_bytes_per_s()
    return HandoffCost(
        transfer_s=transfer,
        conversion=boundary.conversion,
        bytes=boundary.activation_bytes,
    )


def max_slots(problem: Problem, boundary: Boundary) -> int:
    """Total handoff slots the configuration affords (before conversion scratch).

    ``None`` (the default) means "not memory-constrained"; only ``max_buffers``
    applies.  Zero-byte activations also make the budget irrelevant.
    """
    if problem.buffer_budget_bytes is None or boundary.activation_bytes == 0:
        return problem.max_buffers
    return min(problem.max_buffers, problem.buffer_budget_bytes // boundary.activation_bytes)


def max_depth(problem: Problem, boundary: Boundary) -> int:
    """Largest feasible in-flight depth ``d``; 0 means the split cannot run."""
    if not boundary.remote:
        return 1
    slots = max_slots(problem, boundary)
    scratch = 1 if boundary.needs_conversion else 0
    return max(0, slots - scratch)


def evaluate(problem: Problem, split: int, depth: Optional[int] = None) -> Plan:
    """Evaluate one split at a given depth (default: deepest feasible).

    Raises :class:`ConversionUnavailable` if the layouts cannot be bridged and
    :class:`ValueError` if the depth is impossible within the byte budget.
    """
    boundary = problem.boundary(split)
    if not boundary.remote:
        if depth not in (None, 1):
            raise ValueError("single-device plans have no handoff depth")
        a, b = problem.stage_costs(split)
        return Plan(
            split=split,
            depth=1,
            n_layers=problem.n_layers,
            boundary=boundary,
            stage_a_s=a,
            stage_b_s=b,
            handoff=HandoffCost(0.0, None, 0),
            slots=0,
        )

    allowed = max_depth(problem, boundary)
    if allowed < 1:
        raise ValueError(
            f"buffer budget {problem.buffer_budget_bytes} bytes cannot hold "
            f"{boundary.activation_bytes} B per slot"
            + (" plus conversion scratch" if boundary.needs_conversion else "")
        )
    d = allowed if depth is None else depth
    if d < 1 or d > allowed:
        raise ValueError(f"depth {d} not feasible; allowed 1..{allowed}")

    a, b = problem.stage_costs(split)
    return Plan(
        split=split,
        depth=d,
        n_layers=problem.n_layers,
        boundary=boundary,
        stage_a_s=a,
        stage_b_s=b,
        handoff=_handoff(problem, boundary),
        slots=d + (1 if boundary.needs_conversion else 0),
    )


def enumerate_plans(
    problem: Problem,
    objective: Objective,
    depth_policy: str = "best",
    depths: Optional[Iterable[int]] = None,
) -> Report:
    """Exhaustively evaluate every allowed split (and optionally every depth).

    ``depth_policy="best"`` uses the deepest feasible depth per split (steady
    state is monotone in depth, so this is optimal).  ``"shallow"`` pins depth 1.
    Pass ``depths=(1, 2, ...)`` to sweep every depth explicitly; steady state
    then reports the best feasible depth, first output any (they tie).
    """
    candidates: list[Plan] = []
    rejected: list[Rejected] = []

    def depths_for(split: int) -> list[Optional[int]]:
        if depths is not None:
            return list(depths)
        if depth_policy == "shallow":
            return [1]
        return [None]

    for split in problem.candidate_splits():
        for d in depths_for(split):
            try:
                plan = evaluate(problem, split, d)
            except ConversionUnavailable as exc:
                rejected.append(Rejected(split, d or 0, f"conversion: {exc.reason}"))
            except ValueError as exc:
                rejected.append(Rejected(split, d or 0, f"buffers: {exc}"))
            else:
                candidates.append(plan)

    if not candidates:
        return Report(objective, None, [], rejected, problem)
    best = min(candidates, key=lambda p: (p.score(objective), p.split, p.depth))
    return Report(objective, best, candidates, rejected, problem)


def best_split_at_depth(problem: Problem, depth: int, objective: Objective) -> Report:
    return enumerate_plans(problem, objective, depths=[depth])


def compare(problem: Problem) -> tuple[Report, Report]:
    """Best plan under each objective with per-split optimal buffering."""
    return (
        enumerate_plans(problem, Objective.FIRST_OUTPUT),
        enumerate_plans(problem, Objective.STEADY_STATE),
    )


def plan_for_split(problem: Problem, split: int) -> Plan:
    return evaluate(problem, split)


def minimal_sufficient_depth(problem: Problem, split: int, objective: Objective) -> int:
    """Smallest feasible depth that attains this split's best cost.

    When several depths tie (as for first-output, which has no depth term) the
    shallowest is returned — the plan you would deploy if you did not want to
    reserve memory for no measurable gain.  Such a plan can become
    under-buffered after a link slowdown, which is exactly the situation
    :func:`layerpipe.plan.analyse_slowdown` defaults to.
    """
    deepest = max_depth(problem, problem.boundary(split))
    if deepest < 1:
        raise ValueError(f"split {split} infeasible under the buffer budget")
    best = evaluate(problem, split, deepest).score(objective)
    for d in range(1, deepest + 1):
        if evaluate(problem, split, d).score(objective) <= best + 1e-12:
            return d
    return deepest  # pragma: no cover - monotonicity makes this unreachable


def split_table(problem: Problem, objective: Objective) -> list[Plan]:
    """One best plan per split, sorted by split — for tables/reports."""
    out: list[Plan] = []
    for s in problem.candidate_splits():
        try:
            out.append(evaluate(problem, s))
        except (ConversionUnavailable, ValueError):
            continue
    return out
