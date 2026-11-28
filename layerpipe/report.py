#!/usr/bin/env python3
"""Print the planner's decision walkthrough for the two-device example.

Run from the repository root::

    python3 -m layerpipe.report

The output is the scenario the package is built around:

1. Two virtual devices with different native layouts; every remote handoff
   needs a layout conversion plus a buffer slot.
2. Today's best plan per objective (first token vs. per-token).
3. A slowed channel.  For each objective, compare "only add buffers" (same cut,
   deeper handoff buffering) against "only move the cut" (same depth).
4. Why the answers can differ: first-output pays the whole path once and has no
   depth term; steady-state pays only the bottleneck and can be repaired by
   buffering when the link is hurting only through the serialisation term.
"""

from __future__ import annotations

from .cost import Objective
from .example import DEFAULT_SLOWDOWN_FACTOR, build_example
from .plan import Strategy, StrategyComparison, analyse_slowdown, compare_objectives


def _table(problem, objective: Objective) -> str:
    from .cost import split_table

    rows = ["  split  first(ms)  steady(ms)  handoff(ms)  bytes(MB)  depth"]
    for p in split_table(problem, objective):
        rows.append(
            f"  {p.split:>5}  {p.first_output_s * 1e3:>9.2f}  "
            f"{p.steady_state_s * 1e3:>10.2f}  "
            f"{p.handoff.recurring_s * 1e3:>11.2f}  "
            f"{p.boundary.activation_bytes / 1e6:>9.1f}  {p.depth:>5}"
        )
    return "\n".join(rows)


def _verdict_line(cmp: StrategyComparison, objective: Objective) -> str:
    best = cmp.global_best
    gain_b = cmp.gain_of(Strategy.BUFFERS) * 1e3
    gain_r = cmp.gain_of(Strategy.RESPLIT) * 1e3
    return (
        f"  {cmp.winner.value:<9} "
        f"(buffers save {gain_b:7.2f} ms, re-split saves {gain_r:7.2f} ms) "
        f"-> {best.summary(objective)}"
    )


def main() -> None:
    problem = build_example()
    print("=" * 78)
    print("Two-device layer pipeline, layout conversion at the cut")
    print("=" * 78)
    print(
        f"device A: layout {problem.device_a.layout}, "
        f"{problem.device_a.link_bytes_per_s:.3g} B/s, cost x{problem.device_a.cost_scale}\n"
        f"device B: layout {problem.device_b.layout}, "
        f"{problem.device_b.link_bytes_per_s:.3g} B/s, cost x{problem.device_b.cost_scale}\n"
        f"layers: {problem.n_layers}, conversion required at every remote cut, "
        f"max {problem.max_buffers} handoff slots"
    )
    print()
    print("k = number of layers kept on device A; the cut follows layer k-1")
    print("first = ms until the first token leaves the last layer")
    print("steady = ms per token once the pipeline is full")
    print()
    print(_table(problem, Objective.STEADY_STATE))
    print()

    before = compare_objectives(problem)
    print("Today's best plan per objective:")
    print(f"  first-output -> {before.first_output.global_best.summary(Objective.FIRST_OUTPUT)}")
    print(f"  steady-state -> {before.steady_state.global_best.summary(Objective.STEADY_STATE)}")
    print()

    analysis = analyse_slowdown(problem, device="A", factor=DEFAULT_SLOWDOWN_FACTOR)
    print(analysis.summary())
    print()
    print("Split table after the slowdown (same layout, slower channel):")
    print(_table(analysis.problem_after, Objective.STEADY_STATE))
    print()
    print("Lever comparison on the slowed problem (same depth, different cut?):")
    for objective in (Objective.FIRST_OUTPUT, Objective.STEADY_STATE):
        print(_verdict_line(analysis.after._cmp(objective), objective))
    print()
    print("Decision guide:")
    print(
        "  * first-output has no depth term, so 'add buffers' can only match the\n"
        "    baseline; anything better must come from moving the cut.  Its best\n"
        "    move is to put the 1 MB activation on the slow channel (cut after\n"
        "    layer 3 instead of after layer 7).\n"
        "  * steady-state is max(a, b, h, (a+h+b)/d).  With one buffer the\n"
        "    serialisation term dominates and the slow handoff is hugely costly;\n"
        "    deeper buffering removes that term entirely and the balanced cut\n"
        "    becomes stage-bound, so the cheapest repair is to deepen buffering.\n"
        "  * deepen the buffers far enough and the link floor h > max(a, b)\n"
        "    becomes binding; then no amount of buffering helps and both\n"
        "    objectives agree on re-splitting."
    )
    print()

    deep = analyse_slowdown(problem.replace(max_buffers=4), device="A", factor=100)
    print("Extreme slowdown (100x), 4 buffers available:")
    print(f"  first-output -> {deep.after.first_output.winner.value}")
    print(f"  steady-state -> {deep.after.steady_state.winner.value}")
    print(f"  {deep.after.steady_state.global_best.summary(Objective.STEADY_STATE)}")


if __name__ == "__main__":
    main()
