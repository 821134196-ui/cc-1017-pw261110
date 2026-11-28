"""Event-driven timeline validation of the closed-form plan costs.

The planner trusts two closed forms:

* ``first_output = a + b + handoff.first_token``
* ``steady = max(a, b, h, (a + h + b) / d)``

This module recomputes both by simulating every micro-batch on an explicit
timeline with no shared algebra, so tests can cross-check the closed forms on
arbitrary small cases.  Any disagreement over random inputs is a real mismatch,
not a modelling preference: the simulation is the definition, the closed forms
are the fast path.

Timeline model (one cut, ``d`` in-flight handoff slots):

* Stage A is a single resource: token ``m`` starts when A is free *and* the
  handoff slot it will use has drained through stage B (FIFO ring of size
  ``d``).  For ``m < d`` no slot is occupied yet, so only A's availability
  matters.
* The handoff is a single resource: transfer + conversion for token ``m`` runs
  after A finishes it, and stage B for ``m`` starts after the handoff clears.
* Stage B is a single resource.
* Conversion ``setup`` is paid once at ``t=0``, before A's first token.

Because A's start can be delayed by the FIFO ring, the throughput of the line
is the classic flow-shop bound ``max(a, h, b, (a+h+b)/d)``; the simulation
reproduces it exactly for all ``d >= 1`` and all positive stage costs.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cost import Plan, evaluate
from .model import Problem


@dataclass(frozen=True)
class SimResult:
    first_output_s: float
    steady_state_s: float

    def matches(self, plan: Plan, tol: float = 1e-9) -> bool:
        return (
            abs(self.first_output_s - plan.first_output_s) <= tol
            and abs(self.steady_state_s - plan.steady_state_s) <= tol
        )


def simulate(
    problem: Problem,
    split: int,
    depth: int = 0,
    micro_batches: int = 400,
    tail: int = 64,
) -> SimResult:
    """Simulate ``micro_batches`` tokens and report first-out and tail throughput.

    ``depth=0`` uses the plan's own depth (the deepest the configuration
    allows).  A long main phase followed by a short measurement phase lets the
    pipeline reach steady state before the throughput sample is taken; for
    large ``d`` and small stage times, use at least ``10 * d`` tokens.
    """
    plan = evaluate(problem, split)
    d = depth or plan.depth
    a, b, h = plan.stage_a_s, plan.stage_b_s, plan.handoff.recurring_s
    setup = plan.handoff.setup_once_s

    a_free = 0.0
    link_free = 0.0
    b_free = 0.0
    ring: list[float] = []  # projected stage-B finish of each occupied slot
    next_slot = 0
    b_finish: list[float] = []

    for m in range(micro_batches):
        if m >= d:
            release = max(a_free, ring[next_slot])
        else:
            release = a_free
        s_a = release
        f_a = s_a + a
        s_link = max(f_a, link_free)
        f_link = s_link + h
        s_b = max(b_free, f_link)
        f_b = s_b + b

        a_free, link_free, b_free = f_a, f_link, f_b
        if m >= d:
            ring[next_slot] = f_b
            next_slot = (next_slot + 1) % d
        else:
            ring.append(f_b)
        b_finish.append(f_b)

    first = b_finish[0] + setup
    k = min(tail, micro_batches - 1)
    steady = (b_finish[-1] - b_finish[-1 - k]) / k
    return SimResult(first_output_s=first, steady_state_s=steady)


def validate(problem: Problem, split: int, depth: int = 0, **kwargs) -> bool:
    """True when the closed form and the simulation agree for this plan."""
    return simulate(problem, split, depth, **kwargs).matches(evaluate(problem, split, depth or None))
