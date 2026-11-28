"""Strategy comparison: "only add handoff buffers" vs "move the cut".

Given a deployed plan ``(split, depth)`` and the current problem (possibly with a
slowed channel), :func:`analyse` prices out three points on the same scale:

``baseline``
    the deployed plan re-evaluated on the current problem.
``buffer_only``
    same cut, handoff buffers deepened to the largest feasible depth.  Nothing
    else changes — same layers on each device, same conversion, same link.
``resplit``
    the best other cut **at the incumbent depth** (buffers unchanged).  Holding
    depth fixed is what makes the two levers comparable: the question is "same
    buffers, different cut?" — not "best plan overall", which would let both
    change at once and tell you nothing about which lever paid.

The winner is whichever single lever improves on ``baseline`` more.  A plan that
moves the cut *and* deepens buffers is also reported (``global_best``) so the
report can say how much the two levers leave on the table, but it is not
attributed to either lever.

Why first-output and sustained throughput can pick different levers
-------------------------------------------------------------------
``first_output`` contains no depth term: the first token walks the handoff
alone, so deepening buffers changes nothing (``buffer_only == baseline``), and
the only lever that can help is moving the cut.  ``steady_state`` contains
``max(a, b, h, (a+h+b)/d)``: if the slowed link is only hurting through the
``(a+h+b)/d`` term, deepening ``d`` removes that term without touching compute —
that is ``BUFFERS``.  So the same slowdown can legitimately yield
"re-split" for latency and "add buffers" for throughput.  Reporting both is the
point.

The verdicts diverge in a third way too, which follows from the same algebra:
first-output prefers the cut with the **smallest payload** on the remote link
(it sums the one handoff once), while steady-state prefers the cut that
**balances stage times** (it pays the larger stage forever).  A cut can be
cheapest to traverse yet leave one device idle — good for time-to-first-token,
bad for throughput.

When the lever verdicts do *not* diverge, the asymmetry is still visible as a
different winning cut, and both fall out of the exhaustive search rather than
from any hand-tuned heuristic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .cost import (
    Objective,
    Plan,
    enumerate_plans,
    evaluate,
    minimal_sufficient_depth,
)
from .model import ConversionUnavailable, Problem


class Strategy(str, Enum):
    UNCHANGED = "unchanged"
    BUFFERS = "buffers"
    RESPLIT = "resplit"


@dataclass(frozen=True)
class Option:
    name: str
    plan: Plan

    def delta_s(self, baseline: Plan, objective: Objective) -> float:
        """Change in objective versus baseline (negative is better)."""
        return self.plan.score(objective) - baseline.score(objective)


@dataclass(frozen=True)
class StrategyComparison:
    objective: Objective
    baseline: Plan
    buffer_only: Plan
    resplit: Optional[Plan]
    global_best: Plan
    winner: Strategy

    def gain_of(self, strategy: Strategy) -> float:
        """Seconds saved versus baseline (non-negative for a good lever).

        ``BUFFERS`` with a split that cannot deepen (already at the budget cap)
        returns 0.  ``RESPLIT`` with no feasible alternative split returns 0.
        """
        base = self.baseline.score(self.objective)
        if strategy is Strategy.BUFFERS:
            return base - self.buffer_only.score(self.objective)
        if strategy is Strategy.RESPLIT:
            return 0.0 if self.resplit is None else base - self.resplit.score(self.objective)
        if strategy is Strategy.UNCHANGED:
            return 0.0
        raise KeyError(strategy)

    def winning_gain_s(self) -> float:
        return max(self.gain_of(Strategy.BUFFERS), self.gain_of(Strategy.RESPLIT))

    def relative_gain(self) -> float:
        base = self.baseline.score(self.objective)
        return 0.0 if base == 0 else self.winning_gain_s() / base

    def headroom_s(self) -> float:
        """What the combined optimum would add on top of the winning lever."""
        return self.baseline.score(self.objective) - self.global_best.score(self.objective)

    def options(self) -> list[Option]:
        out = [Option("baseline", self.baseline), Option("buffer_only", self.buffer_only)]
        if self.resplit is not None:
            out.append(Option("resplit", self.resplit))
        return out


def _try(problem: Problem, split: int, depth: Optional[int]) -> Optional[Plan]:
    try:
        return evaluate(problem, split, depth)
    except (ConversionUnavailable, ValueError):
        return None


def _deepest_same_split(problem: Problem, split: int) -> Optional[Plan]:
    return _try(problem, split, None)


def analyse(
    problem: Problem,
    objective: Objective,
    incumbent: Optional[tuple[int, int]] = None,
) -> StrategyComparison:
    """Compare the single levers around ``incumbent = (split, depth)``.

    When ``incumbent`` is omitted, the problem's own optimum (split at the
    shallowest depth that achieves it) is the baseline: nothing can improve,
    so the answer is ``UNCHANGED``.  Deployments should pass the plan they
    actually run.
    """
    report = enumerate_plans(problem, objective)
    if report.best is None:
        raise ValueError("no feasible plan for this problem/objective")

    if incumbent is None:
        split0 = report.best.split
        depth0 = minimal_sufficient_depth(problem, split0, objective)
    else:
        split0, depth0 = incumbent

    baseline = _try(problem, split0, depth0)
    if baseline is None:
        raise ValueError(
            f"incumbent (split={split0}, depth={depth0}) is infeasible on this problem"
        )

    buffer_only = _deepest_same_split(problem, split0) or baseline

    # Try every other cut the problem allows at the incumbent depth.  Do not
    # derive this list from ``report.candidates``: a split that is infeasible
    # at its own best depth may still be feasible (and better) at the
    # incumbent's depth.
    other_splits = [s for s in problem.candidate_splits() if s != split0]
    resplit_candidates = [
        plan for s in other_splits if (plan := _try(problem, s, depth0)) is not None
    ]
    resplit = (
        min(resplit_candidates, key=lambda p: (p.score(objective), p.split))
        if resplit_candidates
        else None
    )

    global_best = report.best

    eps = 1e-12
    gain_buffers = baseline.score(objective) - buffer_only.score(objective)
    gain_resplit = (
        baseline.score(objective) - resplit.score(objective) if resplit else float("-inf")
    )
    if max(gain_buffers, gain_resplit) <= eps:
        winner = Strategy.UNCHANGED
    elif gain_buffers >= gain_resplit:
        winner = Strategy.BUFFERS
    else:
        winner = Strategy.RESPLIT

    return StrategyComparison(
        objective=objective,
        baseline=baseline,
        buffer_only=buffer_only,
        resplit=resplit,
        global_best=global_best,
        winner=winner,
    )


@dataclass
class ObjectiveComparison:
    first_output: StrategyComparison
    steady_state: StrategyComparison

    def _cmp(self, objective: Objective) -> StrategyComparison:
        return self.first_output if objective is Objective.FIRST_OUTPUT else self.steady_state

    @property
    def disagree(self) -> bool:
        return self.first_output.winner is not self.steady_state.winner

    def summary(self) -> str:
        lines = []
        for name, cmp in (
            ("first-output", self.first_output),
            ("steady-state", self.steady_state),
        ):
            lines.append(f"{name:>13}: {cmp.winner.value}")
            for opt in cmp.options():
                lines.append(
                    f"    {opt.name:<12} {opt.plan.summary(cmp.objective)}"
                )
            lines.append(
                f"    {'combined':<12} {cmp.global_best.summary(cmp.objective)}"
            )
        if self.disagree:
            lines.append(
                "  note: the two objectives favour different levers — "
                "first-output sums the whole path once (buffers cannot help it), "
                "steady-state pays only the bottleneck (buffers can)."
            )
        return "\n".join(lines)


def compare_objectives(
    problem: Problem, incumbent: Optional[tuple[int, int]] = None
) -> ObjectiveComparison:
    return ObjectiveComparison(
        first_output=analyse(problem, Objective.FIRST_OUTPUT, incumbent),
        steady_state=analyse(problem, Objective.STEADY_STATE, incumbent),
    )


@dataclass
class SlowdownAnalysis:
    """Re-planning after one device's channel slows down."""

    device: str
    factor: float
    before: ObjectiveComparison
    after: ObjectiveComparison
    problem_before: Problem
    problem_after: Problem
    incumbent: Optional[tuple[int, int]]

    def summary(self) -> str:
        lines = [
            f"channel on {self.device} slowed {self.factor:g}x: effective link "
            f"{self.problem_before.effective_link_bytes_per_s():.3g} -> "
            f"{self.problem_after.effective_link_bytes_per_s():.3g} B/s"
        ]
        lines.append("")
        lines.append("after the slowdown — only re-buffer vs only re-split:")
        lines.append(self.after.summary())
        if self.before.disagree and not self.after.disagree:
            lines.append("")
            lines.append(
                "  (before the slowdown the two objectives already disagreed; "
                "the slow channel made the split-vs-buffer choice sharper.)"
            )
        return "\n".join(lines)


def analyse_slowdown(
    problem: Problem,
    *,
    device: Optional[str] = None,
    factor: float = 4.0,
    new_bytes_per_s: Optional[float] = None,
    incumbent: Optional[tuple[int, int]] = None,
) -> SlowdownAnalysis:
    """Slow one device channel and compare the two repair strategies.

    ``incumbent`` is the deployed ``(split, depth)``.  When omitted, the
    deployed plan is each objective's optimum on the *original* problem at the
    shallowest depth that achieved it (``minimal_sufficient_depth`` — you would
    not reserve buffers that bought nothing).  That plan is then re-evaluated
    on the slowed problem, and each objective is asked which single lever
    repairs it.
    """
    device = device or problem.device_a.name
    current = {
        problem.device_a.name: problem.device_a.link_bytes_per_s,
        problem.device_b.name: problem.device_b.link_bytes_per_s,
    }[device]
    slowed = new_bytes_per_s if new_bytes_per_s is not None else current / factor
    after_problem = problem.with_link_speed(device, slowed)

    before = compare_objectives(problem, incumbent)
    if incumbent is not None:
        after = compare_objectives(after_problem, incumbent)
    else:
        deployed = {}
        for objective in Objective:
            best = enumerate_plans(problem, objective).best
            if best is None:  # pragma: no cover - caller must pass a feasible problem
                raise ValueError("no feasible plan before the slowdown")
            deployed[objective] = (best.split, minimal_sufficient_depth(problem, best.split, objective))
        after = ObjectiveComparison(
            first_output=analyse(after_problem, Objective.FIRST_OUTPUT, deployed[Objective.FIRST_OUTPUT]),
            steady_state=analyse(after_problem, Objective.STEADY_STATE, deployed[Objective.STEADY_STATE]),
        )

    return SlowdownAnalysis(
        device=device,
        factor=(factor if new_bytes_per_s is None else current / slowed),
        before=before,
        after=after,
        problem_before=problem,
        problem_after=after_problem,
        incumbent=incumbent,
    )
