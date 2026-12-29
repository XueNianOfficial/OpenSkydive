# Next experiments for continuous control

[简体中文](STREAMING_RESEARCH_AGENDA.md) · [Evidence](../docs/STATUS.en.md) · [Handoff](../docs/AGENT_HANDOFF.en.md) · [Evaluation](../EVALUATION.en.md)

**Can a new instruction on the same screen change the right action in time, and can the policy stop when evidence is insufficient?** These are proposed comparisons. They carry no device reservation or new scores.

| Priority | Alternative explanation | Proposed comparison | Stop condition |
| --- | --- | --- | --- |
| 1 · Reliability | The asynchronous failure is specific to one operator or input | Review natural, revision, gap and reset sequences from dev-v01. Log event IDs, synchronization and the last successful return. Isolate eager and graph paths in separate processes for a new run | Abnormal exit, state mismatch, incomplete evidence or unknown device ownership. Preserve the first failure |
| 2 · Language and stopping | History and click bias suffice without reading the new instruction | Pair two valid goals on identical screens and histories. Add stops and invalid targets. Score first correct proposal, first executable action, missed and premature stops and stale plans | Overall hits rise while stopping or cancellations worsen. Separate examples without reliable labels |
| 3 · Memory and vision | Longer history captures action frequency instead of target identity | Match [Ubuntu targets](DESKTOP_CONTINUITY.en.md) across histories of 0/8/32 steps. Compare GRU, recurrent Transformer and hybrid models at matched capacity, training and visual budgets. Include frozen vision separately | Too few shared targets, incomparable compute or split overlap. Report V1 regressions and early or late first stops |
| 4 · Frame age and cursor | A recent publication or visible cursor guarantees a valid click | Compare full images with native changed regions in isolated synthetic windows. Match no cursor, rendered arrow and separate hotspot. Add same-name overlays, relocation, focus loss and swaps after press | Conflated timestamps, dropped invalidations, accepted external effects or missing release |
| 5 · Compute allocation | Fewer fast calls directly reduce user wait | Compare full computation, compute-and-discard and event skipping before a learned budget. Always handle commands, cancellation, deadlines and receipts. Report calls and host p95 | Worse first responses, incorrect commits, more timeouts or no net benefit. Keep the fixed path |

## Counterexamples

- In [scaling](DESKTOP_SCALE_RESULTS.en.md), swapping nonempty instructions changed aggregate joint hits very little. Removing history had a larger effect. A test of instruction following needs independent labels for the revised goal.
- [Cursor feedback](FLOW_SERVO.en.md) and [target relocation](FLOW_RETRIEVAL.en.md) separate motion from permission to click. [C1](DUPLEX_CAUSAL_HEADLESS_RESULT.md) injects a swap during a gesture.
- [Event skipping](FLOW_ACTIVATION.en.md) exposes missed wakeups. [Duration tests](../tools/stream_clock_blind_results.md) expose long pauses. [Handoff](SESSION_WAIT.en.md) addresses start conditions only.

## Reporting

Fix the baseline, paired unit, failure threshold and exit rules before each run. Separate raw and guarded outcomes. Include all denominators, missed deadlines, wrong input, receipts and end-to-end clocks. Report step counts when demonstrations lack physical timestamps. See the [original ten directions in Chinese](https://github.com/XueNianOfficial/OpenSkydive/blob/3406993d4f6959cd5485b2fc8d1566ce1528fb5d/research/STREAMING_RESEARCH_AGENDA.md) and [source index](../SOURCES.en.md).
