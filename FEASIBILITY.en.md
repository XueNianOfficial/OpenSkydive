# Feasibility of continuous desktop control

[简体中文](FEASIBILITY.md) · [Status](docs/STATUS.en.md) · [Agenda](research/STREAMING_RESEARCH_AGENDA.en.md) · [Sources](SOURCES.en.md)

**A supervised desktop assistant is available. Continuous control remains a research problem.** Missed stops, stale coordinates after a revision and effects caused by another actor prevent unattended deployment. This independent implementation studies observable behavior. It has no access to the original Skydive internals, weights or equivalent evaluation.

## What comparisons support

| Capability | Evidence | Decision |
| --- | --- | --- |
| Retaining a goal | [Recurrent planning](research/RECURRENT.en.md) solved 128/128 constrained delivery tasks. In [Recall](research/RECALL.en.md), writing every paused frame hurt recall | Compare gated writes and hierarchical recurrence under weaker task assumptions. No universal winner is established |
| Fast and deliberative paths | In [Flow](research/FLOW_ACTIVATION.en.md) each seed skipped 46,978 of 79,224 fast calls with identical raw actions. Without wakeup on instructions, correct first responses in one revision set fell from 2,100 to zero | Keep time, revisions, focus, stops and receipts active. Measure tail latency before changing the backbone or training a router |
| Cursor localization | Across 96 static [simulations](research/FLOW_SERVO.en.md), movement history hit 10, a visible arrow 83 and a separate hotspot 96. All three hit only once with constant target velocity | Feedback helps motion. Test identity, movement, occlusion and invalidation separately. An overlay can resemble a control |
| Checking effects | [Relay](research/RELAY.en.md) improved from 15/28 to 28/28 final completions with verification. [Causal controls](research/DUPLEX_CAUSAL_HEADLESS_RESULT.md) demonstrate false success from an external change | Preserve verifiable content. Avoid automatic retries of uncertain or irreversible actions |
| Larger policies | More capacity helped in [V1](research/DESKTOP_RESULTS.en.md). [Further scaling](research/DESKTOP_SCALE_RESULTS.en.md) quadrupled parameters for 0.47 points and about twice the training time | Keep a small baseline and target action bias, stopping and instruction dependence. Recheck the local frozen vision gain |
| 30 ms decisions | [Development timing](research/DESKTOP_SCALE_RESULTS.en.md) starts with ready host inputs. [Interaction timing](research/RECALL_DENSE.en.md) includes more stages | Report decision, revision and effect latency separately. The longer GPU comparison failed. A general real-time guarantee remains unsupported |

## Boundaries

The [architecture guide](docs/INTERNALS.en.md) describes what each experiment actually receives and emits. A plan can be based on an older frame while a previous action is already in flight. Treat a predicted position as a proposal. Test the following requirements separately.

1. **Perception.** Preserve capture time, pointer time and source. Coalesce ordinary frames separately from invalidations, commands and input receipts. Native video has yet to demonstrate a zero-copy path here.
2. **Reasoning.** Use a fast path for local corrections and a slower one for goal relationships. Match instruction swaps, pauses, missing frames and resumption. Unchanged output alone cannot distinguish persistence from ignoring language.
3. **Execution.** Recheck instruction version, focus and target evidence at the last reversible point. Withdraw stale proposals and keep tracking dispatched actions through release and final state.

## Release decision

Retain per-action confirmation in the client. Evaluate policies on synthetic tasks, fixed pages and offline demonstrations. Faster inference cannot compensate for missed revisions, missed stops or long-run instability. See [metrics](EVALUATION.en.md) and [limitations](docs/STATUS.en.md).

The [initial 2026-12-21 investigation](https://github.com/XueNianOfficial/OpenSkydive/blob/3406993d4f6959cd5485b2fc8d1566ce1528fb5d/FEASIBILITY.en.md) preserves its product, implementation and cost assumptions. Recheck prices and product availability before using them.
