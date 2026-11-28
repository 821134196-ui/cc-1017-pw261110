# layerpipe

A small, exhaustive planner for **splitting a transformer model's layers
across two virtual accelerators**, where the two devices use different tensor
layouts and every remote handoff therefore needs a layout conversion plus
handoff buffering.

It answers three questions:

1. **Where should the cut go?**  Layers `[0, k)` on device A, `[k, N)` on B.
   Intra-stage boundaries are free; the single remote boundary pays transfer,
   conversion and buffering.
2. **What does "good" mean?**  Two objectives that can disagree are reported
   side by side — time-to-first-token and sustained tokens/second.
3. **A channel got slower.  Do I add buffers or move the cut?**  The planner
   prices both single-lever repairs and says which wins, per objective.

Everything is closed-form and exhaustively enumerated over split points
(and, on request, over buffer depths), with an independent event-driven
simulator used by the tests to validate the closed forms.

## Model, in one paragraph

* **Stage** — a run of consecutive layers on one device.  Two stages per plan.
* **Layout** — a device's native tensor layout (`"row"` / `"col"`).  A cut
  between different layouts needs a `Conversion(setup_once, per_MB)`; if the
  producing layer can emit the consumer's layout (`Layer.output_layout`), the
  cut is conversion-free.  For layers *inside* a stage, a local relayout is
  folded into their cost and is not modelled.
* **Handoff buffers** — `d` in-flight slots.  One slot holds one activation; a
  conversion additionally reserves one scratch slot.  Budget can be byte-
  bounded (`buffer_budget_bytes`) or unconstrained, and `max_buffers` caps depth.

### Objectives

| objective | formula |
|---|---|
| time to first token | `a + b + setup + latency + bytes/BW + conversion(bytes)` |
| steady tokens/second | inverse of `max(a, b, h, (a + h + b) / d)` |

where `a`, `b` are stage compute times, `h` the recurring per-token handoff cost
(transfer + conversion), `setup` the one-off conversion cost, and `d` the
handoff depth.  The steady-state expression is the classic three-resource
flow-line bound; `tests/test_sim.py` and `tests/test_cost.py` check it against a
timeline simulation over random geometries.

The two objectives disagree structurally:

* first-output **sums** the pipeline once and has **no depth term** — buffering
  can never help it; it prefers the cut with the **smallest payload** across the
  link;
* steady-state takes the **max** and pays the handoff **every token** — it
  prefers the **balanced** cut, and buffering can repair a slow link as long as
  the link is not itself the bottleneck.

So one cut can be best for latency and another for throughput, and after a
slowdown one objective may prefer re-splitting while the other prefers deeper
buffering.  `layerpipe.plan.analyse_slowdown` demonstrates both cases.

## Quick start

```python
from layerpipe import build_example, compare_objectives, analyse_slowdown

problem = build_example()

# today's optimum under each objective
before = compare_objectives(problem)
print(before.first_output.global_best.summary(...))
print(before.steady_state.global_best.summary(...))

# device A's channel is 20x slower: buffers or a new cut?
analysis = analyse_slowdown(problem, device="A", factor=20)
print(analysis.summary())
```

Run the walkthrough:

```bash
python3 -m layerpipe.report
```

Expected shape of the answer for the bundled example (10 layers, device B 1.4x
slower per layer, every cut converted):

* before the slowdown, first-output picks the cut after layer 7 (8 MB on the
  link) while steady-state picks the balanced cut after layer 5;
* after a 20x slowdown of A's channel, first-output says **re-split** (move the
  cut to after layer 3, where only 1 MB crosses) while steady-state says
  **add buffers** (the existing cut's stage times dominate once depth absorbs
  the serialisation term);
* slow the channel hard enough that the link floor `h > max(a, b)` binds and
  buffering stops helping — then both objectives agree on re-splitting.

## Tests

No third-party dependencies:

```bash
python3 -m unittest discover -s tests -v
```

## Layout

| module | role |
|---|---|
| `layerpipe/model.py` | devices, layers, conversions, cuts, validation |
| `layerpipe/cost.py` | objectives, buffer limits, exhaustive search |
| `layerpipe/sim.py` | independent timeline simulator (test oracle) |
| `layerpipe/plan.py` | buffers-vs-resplit comparison, slowdown analysis |
| `layerpipe/example.py` | the documented scenario |
| `layerpipe/report.py` | human-readable walkthrough |
